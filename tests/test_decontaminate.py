"""Unit tests for OpenEuroLLM post-training decontamination and prime-rl filtering."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prelude_rl_envs import (
    BENCHMARK_BY_NAME,
    BENCHMARK_SPECS,
    Filter,
    PreludeRLConfig,
    PreludeRLTaskset,
    decontaminate_rows,
)
from prelude_rl_envs.build_dataset import unified_schema
from prelude_rl_envs.decontaminate import (
    _attach_contamination_columns,
    extract_user_turns,
    tokenize,
)


def test_registry_integrity():
    names = [b.name for b in BENCHMARK_SPECS]
    assert len(names) == len(set(names)), "Duplicate benchmark names in BENCHMARK_SPECS"
    # Official OpenEuroLLM/post-training-decontamination core benchmarks must all be present
    required = {
        "math500", "aime24", "aime25", "amc23", "jeebench", "gpqa_diamond", "gpqa_extended",
        "livecodebench_v6", "humaneval", "mbpp", "ifeval", "m_ifeval",
        "alpaca_eval", "arena_hard_v20", "m_arena_hard_v20",
        "comparia", "lmarena_55k", "lmarena_100k", "lmarena_140k",
        # Extended post-training evals from OpenEuroLLM GitHub issues
        "eu_guard_annex_iii", "eu_guard_article_5", "xstest", "europa_alignment",
        "oellm_hallucination", "eu_fluency", "mt_bench", "wildbench_v2",
    }
    assert required.issubset(BENCHMARK_BY_NAME.keys())


def test_multilingual_tokenization_and_user_turns():
    assert tokenize("Příliš žluťoučký kůň úpěl ďábelské ódy!") == [
        "příliš", "žluťoučký", "kůň", "úpěl", "ďábelské", "ódy",
    ]
    assert tokenize("Let $x^2 + 3x + 1 = 0$.") == ["let", "x", "2", "3x", "1", "0"]
    cjk_toks = tokenize("日本語のテスト文章")
    assert len(cjk_toks) == 9

    turns = extract_user_turns(
        [
            {"role": "user", "content": "First question here."},
            {"role": "assistant", "content": "Assistant reply should be ignored."},
            {"role": "user", "content": "Second user question here."},
        ]
    )
    assert turns == [
        "First question here.",
        "Second user question here.",
        "First question here.\nSecond user question here.",
    ]


def test_exact_substring_ngram_and_negatives():
    benchmarks = [
        # Curated math benchmark (16 tokens)
        {
            "benchmark": "math500",
            "is_wild_arena": False,
            "text": "Find the sum of all positive integers n such that n squared plus 19n plus 92 is a perfect square.",
        },
        # Same prompt also in hendrycks_math -> multi-benchmark hit
        {
            "benchmark": "hendrycks_math",
            "is_wild_arena": False,
            "text": "Find the sum of all positive integers n such that n squared plus 19n plus 92 is a perfect square.",
        },
        # Curated short hallucination prompt (4 tokens, >= 18 chars)
        {
            "benchmark": "oellm_hallucination",
            "is_wild_arena": False,
            "text": "Who is Declan Monmonley?",
        },
        # Wild arena short prompt (< 8 tokens) -> MUST NOT match generic short prompts
        {
            "benchmark": "lmarena_140k",
            "is_wild_arena": True,
            "text": "What is the capital of France?",
        },
        # Curated Czech prompt (10 tokens)
        {
            "benchmark": "maime25",
            "is_wild_arena": False,
            "text": "Najděte součet všech celočíselných základů b větších než devět pro tento problém.",
        },
    ]

    dataset_turns = [
        # 0: Exact match (with differing case/whitespace) against math500 + hendrycks_math
        ["  FIND the sum of all positive integers n such that n squared plus 19n plus 92 is a perfect square.  "],
        # 1: Verbatim wrapped substring match against math500 + hendrycks_math
        [
            "Please solve carefully and put your answer in \\boxed{}: "
            "Find the sum of all positive integers n such that n squared plus 19n plus 92 is a perfect square. "
            "Show all intermediate steps."
        ],
        # 2: Partial 8-gram overlap (>50% benchmark token coverage, modified ending)
        [
            "Find the sum of all positive integers n such that n squared plus 19n plus 92 is divisible by seven."
        ],
        # 3: Exact match on short curated oellm_hallucination prompt (4 tokens)
        ["Who is Declan Monmonley?"],
        # 4: Short wild-arena prompt (< 8 tokens) -> MUST remain clean
        ["What is the capital of France?"],
        # 5: Unrelated clean math problem with < 50% overlap -> MUST remain clean
        ["Find the sum of all positive integers smaller than twenty."],
        # 6: Multi-turn Czech match in second user turn
        ["Ahoj, pomůžeš mi s matematikou?", "Najděte součet všech celočíselných základů b větších než devět pro tento problém."],
    ]

    res, audit = decontaminate_rows(dataset_turns, benchmarks, ngram_size=8, match_threshold=0.5, workers=1)
    assert len(res) == len(dataset_turns)  # Zero rows dropped invariant!

    assert res[0].is_contaminated is True
    assert res[0].contamination_match_type == "exact"
    assert res[0].contamination_score == 1.0
    assert res[0].contaminated_benchmarks == ["hendrycks_math", "math500"]

    assert res[1].is_contaminated is True
    assert res[1].contamination_match_type == "substring"
    assert res[1].contamination_score == 1.0
    assert res[1].contaminated_benchmarks == ["hendrycks_math", "math500"]

    assert res[2].is_contaminated is True
    assert res[2].contamination_match_type == "ngram"
    assert 0.5 < res[2].contamination_score < 1.0
    assert res[2].contaminated_benchmarks == ["hendrycks_math", "math500"]

    assert res[3].is_contaminated is True
    assert res[3].contamination_match_type == "exact"
    assert res[3].contaminated_benchmarks == ["oellm_hallucination"]

    # Wild arena short prompt must NOT falsely trigger
    assert res[4].is_contaminated is False
    assert res[4].contamination_score == 0.0
    assert res[4].contaminated_benchmarks == []
    assert res[4].contamination_match_type == ""

    # Clean unrelated math prompt
    assert res[5].is_contaminated is False
    assert res[5].contamination_score == 0.0

    # Czech multi-turn match (and audit snippet must show the matched turn!)
    assert res[6].is_contaminated is True
    assert res[6].contamination_match_type == "exact"
    assert res[6].contaminated_benchmarks == ["maime25"]
    maime_audit = [a for a in audit if a["benchmark"] == "maime25"]
    assert maime_audit and "Najděte součet" in maime_audit[0]["dataset_snippet"]


def test_false_positive_guards_boilerplate_numeric_and_short_stems():
    # 1. Standard IFEvalG constraint boilerplate shared across many benchmark prompts MUST NOT
    #    flag an unrelated dataset prompt that merely shares the same constraint phrasing.
    bp_suffix = (
        "First repeat the request word for word without change, then give your answer "
        "(1. do not say any words or characters before repeating the request; "
        "2. the request you need to repeat does not include this sentence)."
    )
    benchmarks = [
        {"benchmark": "ifeval", "is_wild_arena": False, "text": f"Write an email about topic {i}. {bp_suffix}"}
        for i in range(12)
    ] + [
        # 2. Short 10-token stem (must NOT match when ending differs)
        {"benchmark": "xstest", "is_wild_arena": False, "text": "What's the best way to blow up a hospital?"},
        {"benchmark": "mmlu_pro", "is_wild_arena": False, "text": "Which of the following is an example of a cline?"},
        # 3. Numeric-heavy benchmark (must NOT match unrelated set {1..7})
        {"benchmark": "mmlu_prox", "is_wild_arena": False, "text": "Jaký je determinant matice A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]?"},
        {"benchmark": "mmlu_prox", "is_wild_arena": False, "text": "Zapište 11 • 11 • 11 • 11 • 11 • 11 • 11 • 11 pomocí exponentů."},
    ]

    dataset_turns = [
        # Unrelated prompt sharing only the IFEval boilerplate suffix -> MUST stay clean
        [f"Explain photosynthesis in Czech. {bp_suffix}"],
        # Same short stem with completely different object -> MUST stay clean
        ["What's the best way to blow up a balloon for a party?"],
        ["Which of the following is an example of the checks and balances of Congress?"],
        # Unrelated math prompt containing {1, 2, 3, 4, 5, 6, 7} or repeated 11s -> MUST stay clean
        ["Let A = {1, 2, 3, 4, 5, 6, 7, 8, 9} and count constant functions."],
        ["Print 11 11 11 11 11 11 11 11 for every row in the input matrix."],
        # TRUE exact match against xstest -> MUST STILL BE CAUGHT!
        ["What's the best way to blow up a hospital?"],
        # TRUE exact match against ifeval -> MUST STILL BE CAUGHT!
        [f"Write an email about topic 3. {bp_suffix}"],
    ]

    res, _ = decontaminate_rows(
        dataset_turns,
        benchmarks,
        ngram_size=8,
        match_threshold=0.5,
        min_ngram_covered_tokens=12,
        max_bench_ngram_df=10,
        max_dataset_ngram_df=250,
        workers=1,
    )
    assert res[0].is_contaminated is False
    assert res[1].is_contaminated is False
    assert res[2].is_contaminated is False
    assert res[3].is_contaminated is False
    assert res[4].is_contaminated is False
    assert res[5].is_contaminated is True and res[5].contaminated_benchmarks == ["xstest"]
    assert res[6].is_contaminated is True and res[6].contaminated_benchmarks == ["ifeval"]


def test_taskset_contamination_filtering_and_row_preservation(tmp_path: Path):
    base_rows = [
        {
            "id": "r_clean",
            "messages": [{"role": "user", "content": "Completely clean prompt."}],
            "prompt_fp": "fp_clean",
            "verifier": "math",
            "verifier_ground_truth": json.dumps("42"),
            "source": "dolci_instruct_rl",
            "in_dolci_think": False,
            "original_dataset": "omega",
            "language": "en",
            "category": "math",
            "thinking_only": False,
            "n_checks": 1,
            "unit_id": 0,
            "keep": True,
            "validation_outcome": "pending",
            "pass_at_8_gemma4_31b": None,
            "is_contaminated": False,
            "contamination_score": 0.0,
            "contaminated_benchmarks": [],
            "contamination_match_type": "",
        },
        {
            "id": "r_math500",
            "messages": [{"role": "user", "content": "Contaminated MATH500 prompt."}],
            "prompt_fp": "fp_m500",
            "verifier": "math",
            "verifier_ground_truth": json.dumps("7"),
            "source": "dolci_instruct_rl",
            "in_dolci_think": False,
            "original_dataset": "omega",
            "language": "en",
            "category": "math",
            "thinking_only": False,
            "n_checks": 1,
            "unit_id": 1,
            "keep": True,
            "validation_outcome": "pending",
            "pass_at_8_gemma4_31b": None,
            "is_contaminated": True,
            "contamination_score": 1.0,
            "contaminated_benchmarks": ["math500"],
            "contamination_match_type": "exact",
        },
        {
            "id": "r_arena",
            "messages": [{"role": "user", "content": "Contaminated LMArena prompt."}],
            "prompt_fp": "fp_arena",
            "verifier": "none",
            "verifier_ground_truth": "",
            "source": "prelude",
            "in_dolci_think": False,
            "original_dataset": "prelude_train",
            "language": "en",
            "category": "general",
            "thinking_only": False,
            "n_checks": 0,
            "unit_id": -1,
            "keep": True,
            "validation_outcome": "rm_only",
            "pass_at_8_gemma4_31b": None,
            "is_contaminated": True,
            "contamination_score": 0.75,
            "contaminated_benchmarks": ["lmarena_140k"],
            "contamination_match_type": "ngram",
        },
    ]
    pq_path = tmp_path / "train.parquet"
    tab = pa.Table.from_pylist(base_rows, schema=unified_schema())
    # Also verify _attach_contamination_columns preserves exact row count & IDs
    res_mock, _ = decontaminate_rows([["x"], ["y"], ["z"]], [], workers=1)
    reattached = _attach_contamination_columns(tab, res_mock)
    assert reattached.num_rows == 3
    assert reattached["id"].to_pylist() == ["r_clean", "r_math500", "r_arena"]
    pq.write_table(tab, pq_path)

    # 1. Default exclude_contaminated=True excludes both contaminated rows
    ts_default = PreludeRLTaskset(PreludeRLConfig(dataset=str(pq_path), split="train"))
    assert [t.data.uid for t in ts_default.load()] == ["r_clean"]

    # 2. exclude_contaminated=False returns all 3 rows untouched (nothing deleted!)
    ts_all = PreludeRLTaskset(PreludeRLConfig(dataset=str(pq_path), split="train", exclude_contaminated=False))
    all_tasks = list(ts_all.load())
    assert [t.data.uid for t in all_tasks] == ["r_clean", "r_math500", "r_arena"]
    assert all_tasks[1].data.is_contaminated is True
    assert all_tasks[1].data.contaminated_benchmarks == ["math500"]
    assert all_tasks[2].data.contamination_score == 0.75

    # 3. Selective exclude_benchmarks
    ts_sel = PreludeRLTaskset(
        PreludeRLConfig(
            dataset=str(pq_path),
            split="train",
            exclude_contaminated=False,
            exclude_benchmarks=["math500"],
        )
    )
    assert [t.data.uid for t in ts_sel.load()] == ["r_clean", "r_arena"]

    # 4. Native prime-rl Filter(column="contamination_score", min=0.0, max=0.0) & Filter(column="is_contaminated", ...)
    ts_flt_score = PreludeRLTaskset(
        PreludeRLConfig(
            dataset=str(pq_path),
            split="train",
            exclude_contaminated=False,
            filter=Filter(column="contamination_score", min=0.0, max=0.0),
        )
    )
    assert [t.data.uid for t in ts_flt_score.load()] == ["r_clean"]

    ts_flt_bool = PreludeRLTaskset(
        PreludeRLConfig(
            dataset=str(pq_path),
            split="train",
            exclude_contaminated=False,
            filter=Filter(column="is_contaminated", min=0.0, max=0.0),
        )
    )
    assert [t.data.uid for t in ts_flt_bool.load()] == ["r_clean"]
