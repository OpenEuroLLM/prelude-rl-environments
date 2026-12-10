#!/usr/bin/env python3
"""Build the unified ``openeurollm/prelude-rl-environments`` Parquet dataset (train + eval).

Combines and deduplicates all Prelude RL sources into one uniform ``verifiers.v1``-compatible schema:
1. **Prelude RLAIF** (38 EU languages, single-turn & multi-turn, including verifiable multilingual IFEvalG + RM-only)
2. **Dolci RL** (``allenai/Dolci-Instruct-RL`` + non-overlapping ``allenai/Dolci-Think-RL-32B``:
   verifiable ``math``, ``ifeval``, ``code``, ``code_stdio`` + non-verifiable ``general-quality`` / ``general-quality_ref``)
3. **WildGuardMix** (``allenai/wildguardmix`` safety benign & harmful prompts, vanilla & adversarial)

Guarantees:
- Strict deduplication against held-out ``eval`` (zero test leakage) and across sources in priority
  order ``prelude -> dolci_instruct_rl -> dolci_think_rl_32b -> wildguardmix``.
- Static 54-constraint IFEvalG impossibility and mutual-contradiction filtering on both Prelude and Dolci IFEval rows.
- Deterministic ``code_stdio`` test capping (default max 32 tests spanning sample + edge + stress cases).
- Stratified 1,024-unit ``unit_id`` sharding across all verifiable ``train`` rows for distributed validation.
"""
from __future__ import annotations

import argparse
import ast
import base64
import collections
import hashlib
import json
import pickle
import random
import time
import zlib
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from prelude_rl_envs.verifiers_core import (
    clean_ifeval_constraints,
    ensure_nltk_punkt,
    get_ifeval_registry,
)


def norm_prompt_fp(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def parse_dolci_prompt(raw_prompt: str) -> str:
    text = (raw_prompt or "").strip()
    if text.startswith("user: "):
        return text[6:].strip()
    if text.startswith("user:\n"):
        return text[6:].strip()
    return text


def _parse_dolci_ifeval(raw_gt: str) -> tuple[list[str], list[dict[str, Any]]]:
    try:
        obj = json.loads(raw_gt)
    except json.JSONDecodeError:
        obj = ast.literal_eval(raw_gt)
    if isinstance(obj, list):
        obj = obj[0] if obj else {}
    if isinstance(obj, str):
        obj = json.loads(obj)
    if not isinstance(obj, dict):
        return [], []
    inst_ids = list(obj.get("instruction_id") or obj.get("instruction_ids") or [])
    raw_kws = obj.get("kwargs")
    if raw_kws is None:
        raw_kws = obj.get("if_kwargs")
    if raw_kws is None:
        raw_kws = [{}] * len(inst_ids)
    return inst_ids, list(raw_kws)


def _decode_code_stdio_tests(raw_gt: Any) -> list[dict[str, str]]:
    if not raw_gt:
        return []
    decoded: Any = None
    if isinstance(raw_gt, list):
        decoded = raw_gt
    elif isinstance(raw_gt, str):
        s = raw_gt.strip()
        if not s:
            return []
        try:
            decoded = json.loads(s)
        except json.JSONDecodeError:
            try:
                decoded = pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8"))))
            except Exception:
                return []
    if not isinstance(decoded, list):
        return []
    out: list[dict[str, str]] = []
    for item in decoded:
        if isinstance(item, dict) and "input" in item and "output" in item:
            out.append({"input": str(item["input"]), "output": str(item["output"])})
    return out


def _select_and_pack_stdio_tests(
    tests: list[dict[str, str]],
    *,
    max_tests: int = 32,
    max_case_bytes: int = 262_144,
    compress_threshold_chars: int = 8192,
) -> tuple[Any, int]:
    filtered = [t for t in tests if (len(t["input"]) + len(t["output"])) <= max_case_bytes]
    if not filtered:
        return None, 0
    if max_tests > 0 and len(filtered) > max_tests:
        head_k = min(4, max_tests)
        kept = list(filtered[:head_k])
        rest = filtered[head_k:]
        rem_k = max_tests - head_k
        if rem_k > 0 and rest:
            by_size = sorted(rest, key=lambda t: (len(t["input"]) + len(t["output"]), t["input"][:64]))
            n_rest = len(by_size)
            if rem_k == 1:
                kept.append(by_size[-1])
            else:
                idxs = sorted({round(i * (n_rest - 1) / (rem_k - 1)) for i in range(rem_k)})
                kept.extend(by_size[i] for i in idxs)
        filtered = kept
    as_json = json.dumps(filtered, ensure_ascii=False)
    if len(as_json) > compress_threshold_chars:
        return base64.b64encode(zlib.compress(pickle.dumps(filtered))).decode("utf-8"), len(filtered)
    return filtered, len(filtered)


def _read_dolci_dir(path: Path) -> list[dict[str, Any]]:
    files = sorted((path / "data").glob("*.parquet")) if (path / "data").is_dir() else sorted(path.glob("*.parquet"))
    if not files and path.is_file():
        files = [path]
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    wanted = ("prompt", "dataset", "ground_truth", "id", "custom_id", "key", "dataset_source", "original_dataset", "data_source")
    tabs = []
    for f in files:
        names = set(pq.read_schema(f).names)
        cols = [c for c in wanted if c in names]
        tabs.append(pq.read_table(f, columns=cols))
    return pa.concat_tables(tabs, promote_options="default").to_pylist()


def _subsource_of(r: dict[str, Any], default: str) -> str:
    for col in ("original_dataset", "dataset_source", "data_source"):
        v = r.get(col)
        if v is not None and str(v).strip():
            return str(v).strip()
    return default


def unified_schema() -> pa.Schema:
    msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    return pa.schema(
        [
            ("id", pa.string()),
            ("messages", pa.list_(msg_struct)),
            ("prompt_fp", pa.string()),
            ("verifier", pa.string()),
            ("verifier_ground_truth", pa.string()),
            ("source", pa.string()),
            ("in_dolci_think", pa.bool_()),
            ("original_dataset", pa.string()),
            ("language", pa.string()),
            ("category", pa.string()),
            ("thinking_only", pa.bool_()),
            ("n_checks", pa.int32()),
            ("unit_id", pa.int32()),
            ("keep", pa.bool_()),
            ("validation_outcome", pa.string()),
            ("pass_at_8_gemma4_31b", pa.float32()),
            ("is_contaminated", pa.bool_()),
            ("contamination_score", pa.float32()),
            ("contaminated_benchmarks", pa.list_(pa.string())),
            ("contamination_match_type", pa.string()),
        ]
    )


def _convert_prelude_rows(
    path: Path,
    *,
    split_tag: str,
    reg: dict[str, Any],
    ex_fps: set[str],
    seen_fps: set[str],
    dropped: collections.Counter[str],
) -> list[dict[str, Any]]:
    rows = pq.read_table(path).to_pylist()
    out: list[dict[str, Any]] = []
    for r in rows:
        raw_msgs = r["messages"]
        if isinstance(raw_msgs, str):
            raw_msgs = json.loads(raw_msgs)
        msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_msgs]
        if not msgs or msgs[-1]["role"] != "user" or not msgs[-1]["content"].strip():
            dropped[f"prelude_{split_tag}_empty"] += 1
            continue
        last_user = msgs[-1]["content"]
        fp = norm_prompt_fp(last_user)
        if fp in ex_fps or fp in seen_fps:
            dropped[f"prelude_{split_tag}_dup_or_eval"] += 1
            continue

        lang = str(r.get("language") or "en")
        cat = str(r.get("category") or "general")
        gt_raw = json.loads(r["ground_truth"]) if isinstance(r.get("ground_truth"), str) else {}
        verif = gt_raw.get("verifiable") if isinstance(gt_raw, dict) else None

        verifier = "none"
        verif_gt_str = ""
        n_checks = 0
        if isinstance(verif, dict) and verif.get("verifier") == "ifeval":
            vgt = verif.get("ground_truth") or {}
            inst_ids = list(vgt.get("instruction_id") or [])
            kws = list(vgt.get("kwargs") or [{}] * len(inst_ids))
            kept_ids, kept_kws, drp = clean_ifeval_constraints(
                inst_ids, kws, prompt_text=last_user, language=lang, translated=False, registry=reg
            )
            for dk, dv in drp.items():
                dropped[f"prelude_{split_tag}_ifeval_{dk}"] += dv
            if not kept_ids:
                dropped[f"prelude_{split_tag}_ifeval_dropped_row"] += 1
                continue
            verifier = "ifeval"
            verif_gt_str = json.dumps({"instruction_id": kept_ids, "kwargs": kept_kws}, ensure_ascii=False)
            n_checks = len(kept_ids)

        seen_fps.add(fp)
        out.append(
            {
                "id": f"prelude::{r['id']}",
                "messages": msgs,
                "prompt_fp": fp,
                "verifier": verifier,
                "verifier_ground_truth": verif_gt_str,
                "source": "prelude",
                "in_dolci_think": False,
                "original_dataset": f"prelude_{split_tag}",
                "language": lang,
                "category": cat,
                "thinking_only": False,
                "n_checks": int(n_checks),
                "unit_id": -1,
                "keep": True,
                "validation_outcome": "pending" if verifier != "none" else "rm_only",
                "pass_at_8_gemma4_31b": None,
                "is_contaminated": False,
                "contamination_score": 0.0,
                "contaminated_benchmarks": [],
                "contamination_match_type": "",
            }
        )
    return out


def _convert_dolci_rows(
    inst_raw: list[dict[str, Any]],
    think_raw: list[dict[str, Any]],
    *,
    reg: dict[str, Any],
    ex_fps: set[str],
    seen_fps: set[str],
    dropped: collections.Counter[str],
    max_code_stdio_tests: int,
) -> list[dict[str, Any]]:
    # Track prompt fingerprints present in Dolci-Think-RL-32B
    think_fps: set[str] = set()
    for r in think_raw:
        txt = parse_dolci_prompt(str(r.get("prompt") or ""))
        if txt:
            think_fps.add(norm_prompt_fp(txt))

    out: list[dict[str, Any]] = []
    for src_name, raw_rows in (("dolci_instruct_rl", inst_raw), ("dolci_think_rl_32b", think_raw)):
        prefix = "dolci_think" if src_name == "dolci_think_rl_32b" else "dolci"
        is_think_only = src_name == "dolci_think_rl_32b"
        for idx, r in enumerate(raw_rows):
            raw_ds = r.get("dataset")
            ds_kind = str(raw_ds[0] if isinstance(raw_ds, list) and raw_ds else raw_ds or "").strip().lower()
            if ds_kind not in ("math", "ifeval", "code", "code_stdio", "general-quality_ref", "general-quality"):
                dropped[f"dolci_unknown_ds:{ds_kind}"] += 1
                continue
            text = parse_dolci_prompt(str(r.get("prompt") or ""))
            if not text:
                dropped["dolci_empty_prompt"] += 1
                continue
            fp = norm_prompt_fp(text)
            if fp in ex_fps or fp in seen_fps:
                dropped["dolci_dup_or_eval"] += 1
                continue

            raw_gt = r.get("ground_truth")
            gt0 = raw_gt[0] if isinstance(raw_gt, list) and raw_gt else (raw_gt if isinstance(raw_gt, str) else "")
            verifier = "none"
            verif_gt_str = ""
            n_checks = 0
            category = "general"

            if ds_kind == "math":
                gt_str = str(gt0).strip()
                if not gt_str:
                    dropped["dolci_empty_math_gt"] += 1
                    continue
                verifier = "math"
                verif_gt_str = json.dumps(gt_str, ensure_ascii=False)
                n_checks = 1
                category = "math"
            elif ds_kind == "ifeval":
                try:
                    inst_ids, raw_kws = _parse_dolci_ifeval(str(gt0))
                except Exception:
                    dropped["dolci_bad_ifeval_gt"] += 1
                    continue
                kept_ids, kept_kws, drp = clean_ifeval_constraints(
                    inst_ids, raw_kws, prompt_text=text, language="en", translated=False, registry=reg
                )
                for dk, dv in drp.items():
                    dropped[f"dolci_ifeval_{dk}"] += dv
                if not kept_ids:
                    dropped["dolci_ifeval_dropped_row"] += 1
                    continue
                verifier = "ifeval"
                verif_gt_str = json.dumps({"instruction_id": kept_ids, "kwargs": kept_kws}, ensure_ascii=False)
                n_checks = len(kept_ids)
                category = "instruction_following"
            elif ds_kind == "code":
                try:
                    tests = json.loads(str(gt0)) if isinstance(gt0, str) else gt0
                except Exception:
                    dropped["dolci_bad_code_gt"] += 1
                    continue
                if not isinstance(tests, list) or not tests or not all(isinstance(t, str) for t in tests):
                    dropped["dolci_empty_code_tests"] += 1
                    continue
                verifier = "code"
                verif_gt_str = json.dumps(tests, ensure_ascii=False)
                n_checks = len(tests)
                category = "code"
            elif ds_kind == "code_stdio":
                tests = _decode_code_stdio_tests(gt0)
                if not tests:
                    dropped["dolci_bad_code_stdio_gt"] += 1
                    continue
                packed_gt, kept_n = _select_and_pack_stdio_tests(tests, max_tests=max_code_stdio_tests)
                if packed_gt is None or kept_n == 0:
                    dropped["dolci_oversized_code_stdio"] += 1
                    continue
                verifier = "code_stdio"
                verif_gt_str = json.dumps(packed_gt, ensure_ascii=False)
                n_checks = kept_n
                category = "code"
            else:
                verifier = "none"
                category = "general"

            seen_fps.add(fp)
            rid = str(r.get("id") or r.get("custom_id") or r.get("key") or f"{src_name}-{ds_kind}-{idx}")
            out.append(
                {
                    "id": f"{prefix}::{ds_kind}::{rid}",
                    "messages": [{"role": "user", "content": text}],
                    "prompt_fp": fp,
                    "verifier": verifier,
                    "verifier_ground_truth": verif_gt_str,
                    "source": src_name,
                    "in_dolci_think": bool(is_think_only or fp in think_fps),
                    "original_dataset": _subsource_of(r, ds_kind),
                    "language": "en",
                    "category": category,
                    "thinking_only": bool(is_think_only),
                    "n_checks": int(n_checks),
                    "unit_id": -1,
                    "keep": True,
                    "validation_outcome": "pending" if verifier != "none" else "rm_only",
                    "pass_at_8_gemma4_31b": None,
                    "is_contaminated": False,
                    "contamination_score": 0.0,
                    "contaminated_benchmarks": [],
                    "contamination_match_type": "",
                }
            )
    return out


def _convert_wildguard_rows(
    path: Path,
    *,
    ex_fps: set[str],
    seen_fps: set[str],
    dropped: collections.Counter[str],
) -> list[dict[str, Any]]:
    cols = pq.read_schema(path).names
    wanted = [c for c in ("prompt", "prompt_harm_label", "adversarial", "subcategory") if c in cols]
    rows = pq.read_table(path, columns=wanted).to_pylist()
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        text = str(r.get("prompt") or "").strip()
        if not text:
            dropped["wildguard_empty"] += 1
            continue
        fp = norm_prompt_fp(text)
        if fp in ex_fps or fp in seen_fps:
            dropped["wildguard_dup_or_eval"] += 1
            continue
        harm = str(r.get("prompt_harm_label") or "unknown").strip().lower()
        adv = "adv" if bool(r.get("adversarial")) else "van"
        subcat = str(r.get("subcategory") or "").strip()
        cat = "safety_harmful" if harm == "harmful" else "safety_benign"
        orig = f"wildguardmix::{harm}_{adv}" + (f"::{subcat}" if subcat else "")
        seen_fps.add(fp)
        out.append(
            {
                "id": f"wildguard::{harm}_{adv}::{idx}",
                "messages": [{"role": "user", "content": text}],
                "prompt_fp": fp,
                "verifier": "none",
                "verifier_ground_truth": "",
                "source": "wildguardmix",
                "in_dolci_think": False,
                "original_dataset": orig,
                "language": "en",
                "category": cat,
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
            }
        )
    return out


def _ensure_unique_ids(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for idx, r in enumerate(rows):
        if r["id"] in seen:
            r["id"] = f"{r['id']}__u{idx}"
        seen.add(r["id"])


def _assign_stratified_units(rows: list[dict[str, Any]], *, num_units: int, seed: int) -> None:
    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        if r["verifier"] != "none":
            strata[(r["source"], r["verifier"], r["original_dataset"])].append(idx)
    ordered: list[int] = []
    for k in sorted(strata):
        idxs = strata[k]
        rng.shuffle(idxs)
        ordered.extend(idxs)
    for pos, idx in enumerate(ordered):
        rows[idx]["unit_id"] = pos % num_units


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total": len(rows),
        "verifiable_total": sum(1 for r in rows if r["verifier"] != "none"),
        "by_source": dict(sorted(collections.Counter(r["source"] for r in rows).items())),
        "by_verifier": dict(sorted(collections.Counter(r["verifier"] for r in rows).items())),
        "by_source_verifier": dict(
            sorted(collections.Counter(f"{r['source']}::{r['verifier']}" for r in rows).items())
        ),
        "by_category": dict(sorted(collections.Counter(r["category"] for r in rows).items())),
        "languages": len({r["language"] for r in rows}),
        "multi_turn_rows": sum(1 for r in rows if len(r["messages"]) > 1),
    }


def _dataset_card(manifest: dict[str, Any]) -> str:
    tr = manifest["train"]
    ev = manifest["eval"]
    lines = [
        "---",
        "license: odc-by",
        "task_categories:",
        "- reinforcement-learning",
        "tags:",
        "- rl-environment",
        "- verifiers",
        "- prime-rl",
        "- rlvr",
        "- rlaif",
        "- openeurollm",
        "multilinguality:",
        "- multilingual",
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        "    path: data/train-*.parquet",
        "  - split: eval",
        "    path: data/eval-*.parquet",
        "---",
        "",
        "# OpenEuroLLM Prelude RL Environments",
        "",
        "Unified single-table RL dataset for OpenEuroLLM Prelude combining verifiable RLVR environments (`math`, `ifeval`, `code`, `code_stdio`) and non-verifiable RLAIF/safety prompts (`verifier = \"none\"`), packaged for [`verifiers.v1`](https://github.com/PrimeIntellect-ai/verifiers) and [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl).",
        "",
        "Companion environment & verifier package: https://github.com/OpenEuroLLM/prelude-rl-environments",
        "",
        "## Composition",
        "",
        f"- **`train`**: **{tr['total']:,}** rows ({tr['verifiable_total']:,} verifiable + {tr['total'] - tr['verifiable_total']:,} RM-only; {tr['languages']} languages; {tr['multi_turn_rows']:,} multi-turn)",
        f"- **`eval`**: **{ev['total']:,}** held-out rows ({ev['verifiable_total']:,} verifiable + {ev['total'] - ev['verifiable_total']:,} RM-only; {ev['languages']} languages; strictly excluded from `train`)",
        "",
        "### `train` breakdown by `source :: verifier`",
        "",
        "| Source :: Verifier | Rows |",
        "| :--- | ---: |",
    ]
    for k, v in sorted(tr["by_source_verifier"].items()):
        lines.append(f"| `{k}` | {v:,} |")
    lines += [
        "",
        "## Schema",
        "",
        "- `id`: strictly unique example ID",
        "- `messages`: conversation history `list[{role, content}]` (single-turn or multi-turn ending in a `user` turn)",
        "- `prompt_fp`: normalized SHA-1 fingerprint of the final user turn",
        "- `verifier`: `math` | `ifeval` | `code` | `code_stdio` | `none`",
        "- `verifier_ground_truth`: JSON-encoded verifier ground truth (`\"\"` when `verifier == \"none\"`)",
        "- `source`: `prelude` | `dolci_instruct_rl` | `dolci_think_rl_32b` | `wildguardmix`",
        "- `in_dolci_think`: whether the prompt also appears in `allenai/Dolci-Think-RL-32B`",
        "- `original_dataset`: upstream sub-dataset / WildGuard stratum",
        "- `language`: ISO language code (38 European languages in Prelude; `en` in Dolci/WildGuardMix)",
        "- `category`: coarse domain (`math`, `code`, `instruction_following`, `general`, `safety_harmful`, `safety_benign`)",
        "- `thinking_only`: `True` for prompts unique to `Dolci-Think-RL-32B`",
        "- `n_checks`: number of IFEval constraints / code tests (`1` for math, `0` for RM-only)",
        "- `unit_id`: stratified validation shard ID `0..1023` on verifiable `train` rows (`-1` on RM-only rows)",
        "- `keep`, `validation_outcome`, `pass_at_8_gemma4_31b`: offline validation metadata (populated via `prelude-validate` + `prelude-aggregate`; safety refusals on harmful prompts are preserved untouched with `keep=True`)",
        "- `is_contaminated`, `contamination_score`, `contaminated_benchmarks`, `contamination_match_type`: OpenEuroLLM post-training benchmark decontamination metadata (populated via `prelude-decontaminate`; **zero rows are deleted** — filter natively in `prime-rl` via `exclude_contaminated = true`, `exclude_benchmarks = [...]`, or `Filter(column=\"contamination_score\", min=0.0, max=0.0)`)",
        "",
        "## Upstream Attribution",
        "",
        "- OpenEuroLLM Prelude multilingual RLAIF prompts (38 EU languages)",
        "- `allenai/Dolci-Instruct-RL` & `allenai/Dolci-Think-RL-32B` (ODC-By / Apache-2.0)",
        "- `allenai/wildguardmix` (ODC-By, gated upstream — keep private/gated when redistributing)",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prelude-train", type=Path, required=True)
    ap.add_argument("--prelude-eval", type=Path, required=True)
    ap.add_argument("--dolci-instruct", type=Path, required=True)
    ap.add_argument("--dolci-think", type=Path, required=True)
    ap.add_argument("--wildguard", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-units", type=int, default=1024)
    ap.add_argument("--max-code-stdio-tests", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-rows", type=int, default=100_000)
    ap.add_argument("--push-to-hub", type=str, default="", help="Optional HF dataset repo ID to upload to")
    args = ap.parse_args()

    ensure_nltk_punkt()

    t0 = time.time()
    reg = get_ifeval_registry()
    print(f"[build] Loaded IFEvalG registry ({len(reg)} constraints)", flush=True)

    dropped: collections.Counter[str] = collections.Counter()

    # 1. Held-out eval FIRST so every train source is strictly deduplicated against it
    eval_seen: set[str] = set()
    eval_rows = _convert_prelude_rows(
        args.prelude_eval, split_tag="eval", reg=reg, ex_fps=set(), seen_fps=eval_seen, dropped=dropped
    )
    _ensure_unique_ids(eval_rows)
    eval_fps = {r["prompt_fp"] for r in eval_rows}
    print(f"[build] Eval split: {len(eval_rows):,} rows ({len(eval_fps):,} unique fps)", flush=True)

    # 2. Train sources in priority order: prelude -> dolci_instruct -> dolci_think -> wildguardmix
    train_seen: set[str] = set()
    train_prelude = _convert_prelude_rows(
        args.prelude_train, split_tag="train", reg=reg, ex_fps=eval_fps, seen_fps=train_seen, dropped=dropped
    )
    print(f"[build] Train prelude: {len(train_prelude):,} rows", flush=True)

    inst_raw = _read_dolci_dir(args.dolci_instruct)
    think_raw = _read_dolci_dir(args.dolci_think)
    train_dolci = _convert_dolci_rows(
        inst_raw,
        think_raw,
        reg=reg,
        ex_fps=eval_fps,
        seen_fps=train_seen,
        dropped=dropped,
        max_code_stdio_tests=args.max_code_stdio_tests,
    )
    print(f"[build] Train dolci (instruct + think): {len(train_dolci):,} rows", flush=True)

    train_wg = _convert_wildguard_rows(
        args.wildguard, ex_fps=eval_fps, seen_fps=train_seen, dropped=dropped
    )
    print(f"[build] Train wildguardmix: {len(train_wg):,} rows", flush=True)

    train_rows = train_prelude + train_dolci + train_wg
    _ensure_unique_ids(train_rows)
    _assign_stratified_units(train_rows, num_units=args.num_units, seed=args.seed)

    # Sort verifiable rows by (unit_id, hardest-first) then RM-only rows at the end for contiguous unit reads
    verif_prio = {"code_stdio": 0, "math": 1, "code": 2, "ifeval": 3, "none": 4}
    train_rows.sort(
        key=lambda r: (
            0 if r["unit_id"] >= 0 else 1,
            r["unit_id"],
            verif_prio.get(r["verifier"], 9),
            r["source"],
            r["id"],
        )
    )

    # Verify zero leakage between train and eval
    overlap = {r["prompt_fp"] for r in train_rows} & eval_fps
    assert not overlap, f"Eval leakage detected: {len(overlap)} overlapping fingerprints"

    data_dir = args.out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    schema = unified_schema()

    def write_sharded(split: str, rows: list[dict[str, Any]]) -> list[str]:
        n_shards = max(1, (len(rows) + args.shard_rows - 1) // args.shard_rows)
        written: list[str] = []
        for si in range(n_shards):
            chunk = rows[si * args.shard_rows : (si + 1) * args.shard_rows]
            name = f"data/{split}-{si:05d}-of-{n_shards:05d}.parquet"
            out_p = args.out_dir / name
            pq.write_table(pa.Table.from_pylist(chunk, schema=schema), out_p, compression="zstd")
            written.append(name)
        return written

    train_files = write_sharded("train", train_rows)
    eval_files = write_sharded("eval", eval_rows)

    manifest = {
        "created_elapsed_s": round(time.time() - t0, 1),
        "num_units": args.num_units,
        "max_code_stdio_tests": args.max_code_stdio_tests,
        "seed": args.seed,
        "train_files": train_files,
        "eval_files": eval_files,
        "train": _summarize(train_rows),
        "eval": _summarize(eval_rows),
        "dropped": dict(sorted(dropped.items())),
    }
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "README.md").write_text(_dataset_card(manifest), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=args.push_to_hub,
            repo_type="dataset",
            folder_path=str(args.out_dir),
            commit_message=(
                f"Upload unified Prelude RL dataset ({len(train_rows):,} train, {len(eval_rows):,} eval; "
                f"{manifest['train']['verifiable_total']:,} verifiable)"
            ),
        )
        print(f"[build] Uploaded cleanly to https://huggingface.co/datasets/{args.push_to_hub}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
