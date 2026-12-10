#!/usr/bin/env python3
"""Aggregate pass@K validation shards, audit 0/8 outcomes, and optionally update the HF dataset.

Outcome policy:
- ``passed``: >= 1 attempt strictly passed the exact RL verifier -> ``keep = True``.
- ``safety_refusal``: 0/K attempts passed AND model refused on safety/harm grounds (e.g. harmful
  IFEval prompts) -> ``keep = True`` (preserved UNTOUCHED for refusal training!).
- ``code_missing_fn_name``: code prompt failed 0/K with 0% tests passing and none of the asserted
  function names appear in the prompt -> ``keep = False``.
- ``truncated_all`` / ``verif_error`` / ``failed_other`` -> ``keep = False``.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from prelude_rl_envs.verifiers_core import is_safety_refusal


def _code_missing_fn_name(prompt_text: str, verifier: str, raw_gt: str, attempts: list[dict[str, Any]]) -> bool:
    if verifier != "code":
        return False
    if not all(str(a.get("detail", "")).startswith("0/") for a in attempts):
        return False
    try:
        tests = json.loads(raw_gt)
        if not isinstance(tests, list):
            return False
        fn_names: set[str] = set()
        skip = {
            "assert", "sorted", "len", "list", "dict", "set", "tuple", "int", "float",
            "str", "abs", "round", "isinstance", "type", "sum", "min", "max", "all",
            "any", "math", "pytest",
        }
        for t in tests[:5]:
            for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", str(t)):
                name = m.group(1)
                if name not in skip:
                    fn_names.add(name)
        return bool(fn_names) and not any(fn in prompt_text for fn in fn_names)
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=str, default="openeurollm/prelude-rl-environments")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--results-dir", type=Path, required=True, help="Directory containing unit_*.parquet shards")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--push-to-hub", type=str, default="", help="Optional HF dataset repo to update with validated train split")
    args = ap.parse_args()

    from datasets import load_dataset

    p = Path(args.dataset)
    if p.is_file() and p.suffix == ".parquet":
        ds_rows = load_dataset("parquet", data_files={args.split: str(p)}, split=args.split).to_list()
    elif p.is_dir():
        files = sorted(str(f) for f in (p / "data").glob(f"{args.split}*.parquet")) or sorted(str(f) for f in p.glob(f"{args.split}*.parquet"))
        ds_rows = load_dataset("parquet", data_files={args.split: files}, split=args.split).to_list()
    else:
        ds_rows = load_dataset(args.dataset, split=args.split).to_list()

    verif_by_id = {r["id"]: r for r in ds_rows if r["verifier"] != "none"}
    seen: dict[str, dict[str, Any]] = {}
    for fp in sorted(args.results_dir.glob("unit_*.parquet")):
        for row in pq.read_table(fp).to_pylist():
            uid = str(row["uid"])
            prev = seen.get(uid)
            if prev is None or (row["passed"] and not prev["passed"]):
                seen[uid] = row

    if not args.allow_partial and len(seen) < len(verif_by_id):
        raise SystemExit(
            f"Incomplete validation: {len(seen):,} / {len(verif_by_id):,} verifiable prompts (pass --allow-partial to inspect)"
        )

    enriched: list[dict[str, Any]] = []
    outcomes_by_uid: dict[str, tuple[str, bool, float]] = {}
    class_counts: collections.Counter[str] = collections.Counter()
    by_src_verif: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    for uid, r in sorted(seen.items()):
        src_row = verif_by_id.get(uid)
        if src_row is None:
            continue
        msgs = src_row["messages"]
        prompt_text = str(msgs[-1]["content"]) if isinstance(msgs, list) and msgs else ""
        atts = json.loads(r["attempt_details_json"])
        if r["passed"]:
            outcome, keep = "passed", True
        elif is_safety_refusal(r["sample_answer"]):
            outcome, keep = "safety_refusal", True
        elif r["verif_error"]:
            outcome, keep = "verif_error", False
        elif r["n_truncated"] >= r["attempts_used"] and r["attempts_used"] > 0:
            outcome, keep = "truncated_all", False
        elif _code_missing_fn_name(prompt_text, src_row["verifier"], src_row["verifier_ground_truth"], atts):
            outcome, keep = "code_missing_fn_name", False
        else:
            outcome, keep = "failed_other", False

        pass_val = 1.0 if r["passed"] else 0.0
        outcomes_by_uid[uid] = (outcome, keep, pass_val)
        class_counts[outcome] += 1
        by_src_verif[f"{src_row['source']}::{src_row['verifier']}"][outcome] += 1
        enriched.append({**r, "outcome": outcome, "keep": keep})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(enriched), args.out_dir / "validation_results.parquet", compression="zstd")

    n = len(enriched)
    n_keep = sum(1 for r in enriched if r["keep"])
    summary = {
        "evaluated": n,
        "total_verifiable": len(verif_by_id),
        "kept_total": n_keep,
        "kept_pct": round(100.0 * n_keep / max(1, n), 3),
        "dropped_total": n - n_keep,
        "dropped_pct": round(100.0 * (n - n_keep) / max(1, n), 3),
        "outcomes": dict(class_counts),
        "by_source_and_verifier": {k: dict(v) for k, v in sorted(by_src_verif.items())},
    }
    (args.out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # Optionally write updated train parquet shards & push back to HF
    if args.push_to_hub or not args.allow_partial:
        from prelude_rl_envs.build_dataset import unified_schema

        updated_rows = []
        for r in ds_rows:
            r2 = dict(r)
            r2.setdefault("is_contaminated", False)
            r2.setdefault("contamination_score", 0.0)
            r2.setdefault("contaminated_benchmarks", [])
            r2.setdefault("contamination_match_type", "")
            if r["id"] in outcomes_by_uid:
                out_lbl, keep_flag, pass_v = outcomes_by_uid[r["id"]]
                r2["validation_outcome"] = out_lbl
                r2["keep"] = keep_flag
                r2["pass_at_8_gemma4_31b"] = pass_v
            updated_rows.append(r2)

        data_dir = args.out_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        shard_rows = 100_000
        n_shards = max(1, (len(updated_rows) + shard_rows - 1) // shard_rows)
        schema = unified_schema()
        for si in range(n_shards):
            chunk = updated_rows[si * shard_rows : (si + 1) * shard_rows]
            pq.write_table(
                pa.Table.from_pylist(chunk, schema=schema),
                data_dir / f"{args.split}-{si:05d}-of-{n_shards:05d}.parquet",
                compression="zstd",
            )
        if args.push_to_hub:
            from huggingface_hub import HfApi

            api = HfApi()
            api.upload_folder(
                repo_id=args.push_to_hub,
                repo_type="dataset",
                folder_path=str(data_dir),
                path_in_repo="data",
                commit_message=f"Update {args.split} with Gemma-4-31B validation ({n_keep:,}/{n:,} verifiable kept)",
            )
            api.upload_file(
                repo_id=args.push_to_hub,
                repo_type="dataset",
                path_or_fileobj=str(args.out_dir / "validation_summary.json"),
                path_in_repo="validation_summary.json",
                commit_message="Upload validation_summary.json",
            )
            print(f"[aggregate] Pushed validated {args.split} split to {args.push_to_hub}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
