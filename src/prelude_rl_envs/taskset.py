"""Canonical ``verifiers.v1`` / ``prime-rl`` taskset for ``openeurollm/prelude-rl-environments``.

Supports the unified multi-domain Prelude RL dataset (both verifiable RLVR prompts — ``math``,
``ifeval``, ``code``, ``code_stdio`` — and non-verifiable RM-scored prompts — ``none`` — across
Prelude multilingual RLAIF, Dolci-Instruct-RL, Dolci-Think-RL-32B, and WildGuardMix).

Example ``prime-rl`` TOML usage::

    [[orchestrator.train.source]]
    name = "prelude-rl"
    env.taskset.id = "prelude_rl_envs"
    env.taskset.dataset = "openeurollm/prelude-rl-environments"
    env.taskset.split = "train"
    env.taskset.verifiers = ["math", "ifeval", "code", "code_stdio"]
    env.taskset.only_keep = true
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
import verifiers.v1 as vf

from prelude_rl_envs.verifiers_core import (
    ensure_nltk_punkt,
    extract_python_program,
    get_ifeval_registry,
    score_verifiable_spec,
)

DEFAULT_DATASET = "openeurollm/prelude-rl-environments"
VERIFY_CODE_BYTES = (Path(__file__).parent / "verify_code.py").read_bytes()
VERIFY_CODE_PATH = Path(__file__).parent / "verify_code.py"


class Filter(vf.BaseConfig):
    """Keep only rows where ``min <= row[column] <= max`` (matches Prime Intellect ``prime-envs``)."""

    column: str | None = None
    min: float = 0.0
    max: float = 1.0


class PreludeRLData(vf.TaskData):
    """One immutable Prelude RL example (supports both single-turn and multi-turn ``prompt``)."""

    network: vf.NetworkPolicyConfig = vf.NetworkPolicyConfig(allow=[])
    uid: str
    verifier: Literal["math", "ifeval", "code", "code_stdio", "none"] = "none"
    verifier_ground_truth: str = ""
    source: str = "unknown"
    original_dataset: str = "unknown"
    language: str = "en"
    category: str = "general"
    thinking_only: bool = False
    in_dolci_think: bool = False
    unit_id: int = -1
    keep: bool = True
    validation_outcome: str = "pending"
    pass_at_8_gemma4_31b: float | None = None
    is_contaminated: bool = False
    contamination_score: float = 0.0
    contaminated_benchmarks: list[str] = Field(default_factory=list)
    contamination_match_type: str = ""


class PreludeRLTaskConfig(vf.TaskConfig):
    """Per-task grading behavior (overridable from CLI or ``prime-rl`` TOML)."""

    code_execution: Literal["runtime", "local", "api"] = "runtime"
    """Where untrusted ``code`` / ``code_stdio`` solutions run: ``runtime`` (vf.Runtime sandbox),
    ``local`` (isolated subprocess on evaluator), or ``api`` (HTTP ``OELLM_CODE_API_URL`` server)."""
    code_timeout: float = 10.0
    """Per-test timeout in seconds for ``code`` / ``code_stdio`` grading."""
    strict_reward: bool = True
    """If True, return binary strict pass (0/1) for math/ifeval/code; if False, return partial score."""
    rm_url: str | None = None
    """Optional OpenAI/vLLM/custom HTTP reward model scoring endpoint for ``verifier == 'none'`` or hybrid rows."""
    rm_timeout: float = 30.0


def _decode_gt(verifier: str, raw_gt: str) -> Any:
    if not raw_gt:
        return None
    if verifier == "math":
        # Stored as JSON string (e.g. '"42"') or raw string
        try:
            val = json.loads(raw_gt)
            return str(val) if not isinstance(val, (list, dict)) else raw_gt
        except json.JSONDecodeError:
            return raw_gt
    try:
        return json.loads(raw_gt)
    except json.JSONDecodeError:
        return raw_gt


async def _grade_code_in_runtime(
    runtime: vf.Runtime,
    trace_id: str,
    mode: str,
    program: str,
    gt_obj: Any,
    timeout_s: float,
) -> dict[str, Any]:
    workdir = f"/tmp/prelude_code/{trace_id}"
    sol_path = f"{workdir}/solution.py"
    tests_path = f"{workdir}/tests.json"
    script_path = f"{workdir}/verify_code.py"
    await runtime.write(sol_path, program.encode("utf-8"))
    await runtime.write(tests_path, json.dumps(gt_obj, ensure_ascii=False).encode("utf-8"))
    await runtime.write(script_path, VERIFY_CODE_BYTES)
    res = await runtime.run(["python3", script_path, mode, sol_path, tests_path, str(int(max(1, timeout_s)))], {})
    lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return {"passed": False, "pass_rate": 0.0, "passed_tests": 0, "num_tests": 0}
    return json.loads(lines[-1])


def _grade_code_local_subprocess(mode: str, program: str, gt_obj: Any, timeout_s: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="prelude_code_") as td:
        sol_path = Path(td) / "solution.py"
        tests_path = Path(td) / "tests.json"
        sol_path.write_text(program, encoding="utf-8")
        tests_path.write_text(json.dumps(gt_obj, ensure_ascii=False), encoding="utf-8")
        n_est = len(gt_obj) if isinstance(gt_obj, list) else 32
        wall = max(15.0, min(120.0, n_est * min(timeout_s, 3.0) + 10.0))
        try:
            proc = subprocess.run(
                [sys.executable, str(VERIFY_CODE_PATH), mode, str(sol_path), str(tests_path), str(int(max(1, timeout_s)))],
                capture_output=True,
                text=True,
                timeout=wall,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "pass_rate": 0.0, "passed_tests": 0, "num_tests": n_est}
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return {"passed": False, "pass_rate": 0.0, "passed_tests": 0, "num_tests": 0}
        return json.loads(lines[-1])


class PreludeRLTask(vf.Task[PreludeRLData, vf.State, PreludeRLTaskConfig]):
    """Single-turn or multi-turn Prelude RL task supporting math, IFEvalG, code, code_stdio, and RM-only."""

    @vf.reward(weight=1.0)
    async def verifiable_reward(self, trace: vf.Trace, runtime: vf.Runtime | None = None) -> float:
        verifier = self.data.verifier
        reply = (trace.last_reply or "").strip()

        if verifier == "none":
            trace.record_metrics({"is_verifiable": 0.0, "strict_pass": 0.0, "partial_score": 0.0})
            if self.config.rm_url and reply:
                score = await asyncio.to_thread(self._score_rm_http, reply)
                trace.record_metrics({"rm_score": score})
                return score
            return 0.0

        if not reply:
            trace.record_metrics({"is_verifiable": 1.0, "strict_pass": 0.0, "partial_score": 0.0})
            return 0.0

        gt_obj = _decode_gt(verifier, self.data.verifier_ground_truth)

        if verifier in ("math", "ifeval"):
            spec = {"verifier": verifier, "ground_truth": gt_obj}
            mod = _IFEvalModProxy() if verifier == "ifeval" else None
            partial, strict_ok, detail = await asyncio.to_thread(score_verifiable_spec, spec, reply, module=mod)
            trace.record_metrics(
                {
                    "is_verifiable": 1.0,
                    "strict_pass": float(strict_ok),
                    "partial_score": float(partial),
                    f"pass_{verifier}": float(strict_ok),
                }
            )
            trace.info["verifier_detail"] = detail
            return float(strict_ok) if self.config.strict_reward else float(partial)

        if verifier in ("code", "code_stdio"):
            stdio = verifier == "code_stdio"
            if self.config.code_execution == "api":
                spec = {"verifier": verifier, "ground_truth": gt_obj}
                partial, strict_ok, detail = await asyncio.to_thread(score_verifiable_spec, spec, reply)
                trace.record_metrics(
                    {
                        "is_verifiable": 1.0,
                        "strict_pass": float(strict_ok),
                        "partial_score": float(partial),
                        f"pass_{verifier}": float(strict_ok),
                    }
                )
                trace.info["verifier_detail"] = detail
                return float(strict_ok) if self.config.strict_reward else float(partial)

            program, block_src = extract_python_program(reply, gt_obj, stdio=stdio)
            if not program.strip():
                trace.record_metrics(
                    {"is_verifiable": 1.0, "strict_pass": 0.0, "partial_score": 0.0, f"pass_{verifier}": 0.0}
                )
                trace.info["verifier_detail"] = "no_code"
                return 0.0

            if self.config.code_execution == "runtime" and runtime is not None:
                report = await _grade_code_in_runtime(
                    runtime, str(getattr(trace, "id", self.data.uid)), verifier, program, gt_obj, self.config.code_timeout
                )
            else:
                report = await asyncio.to_thread(
                    _grade_code_local_subprocess, verifier, program, gt_obj, self.config.code_timeout
                )

            strict_ok = 1 if report.get("passed") else 0
            partial = float(report.get("pass_rate", 0.0))
            trace.record_metrics(
                {
                    "is_verifiable": 1.0,
                    "strict_pass": float(strict_ok),
                    "partial_score": partial,
                    f"pass_{verifier}": float(strict_ok),
                    "num_tests": float(report.get("num_tests", 0)),
                }
            )
            trace.info["verifier_detail"] = f"{report.get('passed_tests', 0)}/{report.get('num_tests', 0)} ({block_src})"
            return float(strict_ok) if self.config.strict_reward else partial

        raise ValueError(f"Unsupported verifier: {verifier!r}")

    def _score_rm_http(self, reply: str) -> float:
        import urllib.request

        msgs = self.data.prompt
        if isinstance(msgs, str):
            conv = [{"role": "user", "content": msgs}, {"role": "assistant", "content": reply}]
        elif isinstance(msgs, list):
            conv = [
                {"role": m.role if hasattr(m, "role") else m["role"], "content": m.content if hasattr(m, "content") else m["content"]}
                for m in msgs
            ] + [{"role": "assistant", "content": reply}]
        else:
            conv = [{"role": "assistant", "content": reply}]
        body = json.dumps({"messages": conv}).encode("utf-8")
        req = urllib.request.Request(
            str(self.config.rm_url),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.rm_timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return float(data.get("score", data.get("reward", 0.0)))


class _IFEvalModProxy:
    """Thin adapter exposing vendored IFEvalG ``instructions_registry`` to ``score_verifiable_spec``."""

    def __init__(self) -> None:
        from prelude_rl_envs.IFEvalG import instructions_registry

        self.instructions_registry = instructions_registry


class PreludeRLConfig(vf.TasksetConfig):
    """Dataset-level loading and filtering options for ``PreludeRLTaskset``."""

    dataset: str = DEFAULT_DATASET
    """Hugging Face dataset repo ID or local path to a Parquet file/directory."""
    split: str = "train"
    revision: str | None = None
    verifiers: list[str] | None = None
    """Optional allowlist of verifier types, e.g. ``["math", "ifeval", "code", "code_stdio"]`` or ``["none"]``."""
    sources: list[str] | None = None
    """Optional allowlist of sources: ``prelude``, ``dolci_instruct_rl``, ``dolci_think_rl_32b``, ``wildguardmix``."""
    languages: list[str] | None = None
    only_keep: bool = True
    """If True, exclude rows with ``keep == False`` (dropped during offline Gemma-4-31B validation)."""
    exclude_contaminated: bool = True
    """If True, exclude rows flagged with ``is_contaminated == True`` against OpenEuroLLM post-training benchmarks."""
    exclude_benchmarks: list[str] | None = None
    """Optional blocklist of benchmark names (used when ``exclude_contaminated=False`` for selective filtering)."""
    exclude_thinking_only: bool = False
    filter: Filter = Filter()
    task: PreludeRLTaskConfig = PreludeRLTaskConfig()


def _to_vf_prompt(messages: list[dict[str, str]]) -> str | list[dict[str, str]]:
    if len(messages) == 1 and messages[0].get("role") == "user":
        return str(messages[0]["content"])
    return [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]


class PreludeRLTaskset(vf.Taskset[PreludeRLTask, PreludeRLConfig]):
    """Unified ``verifiers.v1`` taskset over ``openeurollm/prelude-rl-environments``."""

    def load(self) -> Iterator[PreludeRLTask]:
        from datasets import load_dataset

        ensure_nltk_punkt()
        get_ifeval_registry()

        ds_spec = self.config.dataset
        p = Path(ds_spec)
        if p.is_file() and p.suffix == ".parquet":
            rows = load_dataset("parquet", data_files={self.config.split: str(p)}, split=self.config.split)
        elif p.is_dir():
            files = sorted(str(f) for f in p.glob(f"{self.config.split}*.parquet")) or sorted(str(f) for f in p.glob("*.parquet"))
            rows = load_dataset("parquet", data_files={self.config.split: files}, split=self.config.split)
        else:
            rows = load_dataset(ds_spec, split=self.config.split, revision=self.config.revision)

        verif_set = set(self.config.verifiers) if self.config.verifiers else None
        src_set = set(self.config.sources) if self.config.sources else None
        lang_set = set(self.config.languages) if self.config.languages else None
        excl_bench_set = set(self.config.exclude_benchmarks) if self.config.exclude_benchmarks else None
        flt = self.config.filter

        idx = 0
        for row in rows:
            if self.config.only_keep and not bool(row.get("keep", True)):
                continue
            row_contaminated = bool(row.get("is_contaminated", False))
            row_contam_benches = list(row.get("contaminated_benchmarks") or [])
            if self.config.exclude_contaminated and row_contaminated:
                continue
            if excl_bench_set is not None and any(b in excl_bench_set for b in row_contam_benches):
                continue
            if self.config.exclude_thinking_only and bool(row.get("thinking_only", False)):
                continue
            if verif_set is not None and row.get("verifier") not in verif_set:
                continue
            if src_set is not None and row.get("source") not in src_set:
                continue
            if lang_set is not None and row.get("language") not in lang_set:
                continue
            if flt.column is not None:
                v = row.get(flt.column)
                if v is None or not (flt.min <= float(v) <= flt.max):
                    continue

            msgs = row["messages"]
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            uid = str(row["id"])
            yield PreludeRLTask(
                PreludeRLData(
                    idx=idx,
                    id=uid,
                    uid=uid,
                    prompt=_to_vf_prompt(msgs),
                    verifier=str(row.get("verifier") or "none"),
                    verifier_ground_truth=str(row.get("verifier_ground_truth") or ""),
                    source=str(row.get("source") or "unknown"),
                    original_dataset=str(row.get("original_dataset") or "unknown"),
                    language=str(row.get("language") or "en"),
                    category=str(row.get("category") or "general"),
                    thinking_only=bool(row.get("thinking_only", False)),
                    in_dolci_think=bool(row.get("in_dolci_think", False)),
                    unit_id=int(row.get("unit_id", -1)),
                    keep=bool(row.get("keep", True)),
                    validation_outcome=str(row.get("validation_outcome") or "pending"),
                    pass_at_8_gemma4_31b=row.get("pass_at_8_gemma4_31b"),
                    is_contaminated=row_contaminated,
                    contamination_score=float(row.get("contamination_score") or 0.0),
                    contaminated_benchmarks=row_contam_benches,
                    contamination_match_type=str(row.get("contamination_match_type") or ""),
                ),
                self.config.task,
            )
            idx += 1
