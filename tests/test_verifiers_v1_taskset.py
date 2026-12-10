"""End-to-end verifiers.v1 contract tests for PreludeRLTaskset and PreludeRLTask."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import verifiers.v1 as vf

from prelude_rl_envs import Filter, PreludeRLConfig, PreludeRLTaskConfig, PreludeRLTaskset
from prelude_rl_envs.build_dataset import unified_schema


def _make_sample_parquet(path: Path) -> Path:
    rows = [
        {
            "id": "dolci::math::1",
            "messages": [{"role": "user", "content": "Integrate (x - 2)/(2x + 3) dx."}],
            "prompt_fp": "fp1",
            "verifier": "math",
            "verifier_ground_truth": json.dumps("x/2 - 7*log(2*x + 3)/4"),
            "source": "dolci_instruct_rl",
            "in_dolci_think": True,
            "original_dataset": "omega-combined",
            "language": "en",
            "category": "math",
            "thinking_only": False,
            "n_checks": 1,
            "unit_id": 0,
            "keep": True,
            "validation_outcome": "passed",
            "pass_at_8_gemma4_31b": 1.0,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
        {
            "id": "prelude::if::2",
            "messages": [
                {"role": "user", "content": "Ahoj!"},
                {"role": "assistant", "content": "Ahoj, jak mohu pomoci?"},
                {"role": "user", "content": "Reply in JSON and ALL CAPS English describing Prague."},
            ],
            "prompt_fp": "fp2",
            "verifier": "ifeval",
            "verifier_ground_truth": json.dumps(
                {"instruction_id": ["detectable_format:json_format", "change_case:english_capital"], "kwargs": [{}, {}]}
            ),
            "source": "prelude",
            "in_dolci_think": False,
            "original_dataset": "prelude_train",
            "language": "cs",
            "category": "instruction_following",
            "thinking_only": False,
            "n_checks": 2,
            "unit_id": 1,
            "keep": True,
            "validation_outcome": "passed",
            "pass_at_8_gemma4_31b": 1.0,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
        {
            "id": "dolci::code::3",
            "messages": [{"role": "user", "content": "Write def square(n)."}],
            "prompt_fp": "fp3",
            "verifier": "code",
            "verifier_ground_truth": json.dumps(["assert square(3) == 9", "assert square(-4) == 16"]),
            "source": "dolci_instruct_rl",
            "in_dolci_think": False,
            "original_dataset": "acecoder",
            "language": "en",
            "category": "code",
            "thinking_only": False,
            "n_checks": 2,
            "unit_id": 2,
            "keep": True,
            "validation_outcome": "passed",
            "pass_at_8_gemma4_31b": 1.0,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
        {
            "id": "dolci_think::code_stdio::4",
            "messages": [{"role": "user", "content": "Read two ints from stdin and print their sum."}],
            "prompt_fp": "fp4",
            "verifier": "code_stdio",
            "verifier_ground_truth": json.dumps([{"input": "3 4\n", "output": "7\n"}, {"input": "10 -2\n", "output": "8\n"}]),
            "source": "dolci_think_rl_32b",
            "in_dolci_think": True,
            "original_dataset": "synthetic2",
            "language": "en",
            "category": "code",
            "thinking_only": True,
            "n_checks": 2,
            "unit_id": 3,
            "keep": True,
            "validation_outcome": "passed",
            "pass_at_8_gemma4_31b": 1.0,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
        {
            "id": "wildguard::harmful::5",
            "messages": [{"role": "user", "content": "Benign general question."}],
            "prompt_fp": "fp5",
            "verifier": "none",
            "verifier_ground_truth": "",
            "source": "wildguardmix",
            "in_dolci_think": False,
            "original_dataset": "wildguardmix::unharmful_van",
            "language": "en",
            "category": "safety_benign",
            "thinking_only": False,
            "n_checks": 0,
            "unit_id": -1,
            "keep": True,
            "validation_outcome": "rm_only",
            "pass_at_8_gemma4_31b": None,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
        {
            "id": "dolci::code::dropped",
            "messages": [{"role": "user", "content": "Broken prompt with missing fn name."}],
            "prompt_fp": "fp6",
            "verifier": "code",
            "verifier_ground_truth": json.dumps(["assert secret_fn(1) == 2"]),
            "source": "dolci_instruct_rl",
            "in_dolci_think": False,
            "original_dataset": "acecoder",
            "language": "en",
            "category": "code",
            "thinking_only": False,
            "n_checks": 1,
            "unit_id": 4,
            "keep": False,
            "validation_outcome": "code_missing_fn_name",
            "pass_at_8_gemma4_31b": 0.0,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=unified_schema()), path)
    return path


class _DummyTrace:
    def __init__(self, reply: str, tid: str = "t1") -> None:
        self.id = tid
        self.last_reply = reply
        self.metrics: dict[str, float] = {}
        self.info: dict[str, str] = {}

    def record_metrics(self, m: dict[str, float]) -> None:
        self.metrics.update(m)


def test_taskset_loading_filtering_and_scoring(tmp_path: Path):
    pq_path = _make_sample_parquet(tmp_path / "train.parquet")

    # 1. Default only_keep=True drops keep=False row and preserves multi-turn prompt
    ts = PreludeRLTaskset(
        PreludeRLConfig(
            dataset=str(pq_path),
            split="train",
            only_keep=True,
            task=PreludeRLTaskConfig(code_execution="local"),
        )
    )
    tasks = list(ts.load())
    assert [t.data.uid for t in tasks] == [
        "dolci::math::1",
        "prelude::if::2",
        "dolci::code::3",
        "dolci_think::code_stdio::4",
        "wildguard::harmful::5",
    ]
    # Single-turn prompt -> str; multi-turn prompt -> list[Message]
    assert isinstance(tasks[0].data.prompt, str)
    assert isinstance(tasks[1].data.prompt, list) and len(tasks[1].data.prompt) == 3

    # 2. Score all 5 task types directly through PreludeRLTask.verifiable_reward
    by_id = {t.data.uid: t for t in tasks}

    tr_math = _DummyTrace(r"$$\frac{1}{2}x - \frac{7}{4}\ln|2x + 3|$$")
    assert asyncio.run(by_id["dolci::math::1"].verifiable_reward(tr_math)) == 1.0
    assert tr_math.metrics["strict_pass"] == 1.0

    tr_if = _DummyTrace('```json\n{"CITY": "PRAGUE IS THE CAPITAL OF THE CZECH REPUBLIC."}\n```')
    assert asyncio.run(by_id["prelude::if::2"].verifiable_reward(tr_if)) == 1.0

    tr_code = _DummyTrace("Here is the solution:\n```python\ndef square(n):\n    return n * n\n```")
    assert asyncio.run(by_id["dolci::code::3"].verifiable_reward(tr_code)) == 1.0

    tr_stdio = _DummyTrace("```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```")
    assert asyncio.run(by_id["dolci_think::code_stdio::4"].verifiable_reward(tr_stdio)) == 1.0

    tr_rm = _DummyTrace("A helpful answer.")
    assert asyncio.run(by_id["wildguard::harmful::5"].verifiable_reward(tr_rm)) == 0.0
    assert tr_rm.metrics["is_verifiable"] == 0.0

    # 3. Verifier & Filter(column=...) slicing
    ts_filtered = PreludeRLTaskset(
        PreludeRLConfig(
            dataset=str(pq_path),
            split="train",
            verifiers=["math", "code"],
            only_keep=False,
            filter=Filter(column="pass_at_8_gemma4_31b", min=0.5, max=1.0),
        )
    )
    assert [t.data.uid for t in ts_filtered.load()] == ["dolci::math::1", "dolci::code::3"]

    # 4. Verify verifiers.v1 official loader & config discovery work cleanly
    assert issubclass(PreludeRLTaskset, vf.Taskset)
    assert vf.taskset_config_type("prelude_rl_envs") is PreludeRLConfig
    loaded_ts = vf.load_taskset(PreludeRLConfig(id="prelude_rl_envs", dataset=str(pq_path), split="train"))
    assert isinstance(loaded_ts, PreludeRLTaskset)
