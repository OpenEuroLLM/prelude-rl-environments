#!/usr/bin/env python3
"""Cluster-portable continuous-batching adaptive pass@K validator using Gemma-4-31B-it (thinking).

Works identically on any NVIDIA (CUDA H100/B200/A100) or AMD (ROCm MI250X/MI300X) cluster:
- Loads verifiable rows directly from Hugging Face (``openeurollm/prelude-rl-environments``) or local Parquet.
- Auto-starts a local patched ``prelude_rl_envs.code_api_app`` server unless ``--code-api-url`` is supplied.
- Uses a sliding multi-unit queue (up to ``--max-active-units`` concurrent units) with ``appendleft``
  retry prioritization so retries reuse vLLM's warm KV prefix cache immediately.
- Atomic ``mkdir`` claims with 30s heartbeats and stale-claim recovery let many independent workers /
  Slurm array jobs share one ``--out-dir`` cleanly with graceful ``SIGTERM`` checkpoint flushing.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from prelude_rl_envs.verifiers_core import (
    CodeApiError,
    CodeTestsError,
    ensure_nltk_punkt,
    get_ifeval_registry,
    score_verifiable_spec,
)

STOPPING = False


def _on_term(signum: int, frame: Any) -> None:
    global STOPPING
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    STOPPING = True


def _worker_tag() -> str:
    job = os.environ.get("SLURM_JOB_ID", "local")
    host = socket.gethostname().split(".")[0]
    devs = os.environ.get("CUDA_VISIBLE_DEVICES", os.environ.get("HIP_VISIBLE_DEVICES", "x")).replace(",", "-")
    return f"{job}.{host}.g{devs}"


def _attempt_seed(uid: str, attempt: int) -> int:
    return int(hashlib.md5(f"{uid}#att{attempt}".encode("utf-8")).hexdigest()[:8], 16)


def _find_sub(ids: list[int], sub: list[int]) -> int:
    n = len(sub)
    if n == 0:
        return -1
    if n == 1:
        try:
            return ids.index(sub[0])
        except ValueError:
            return -1
    for k in range(len(ids) - n + 1):
        if ids[k : k + n] == sub:
            return k
    return -1


def split_gemma4_thinking(
    tok: Any,
    token_ids: list[int],
    finish_reason: str,
    stop_ids: set[int],
    channel_end_ids: list[int],
) -> tuple[str, str, bool | None]:
    """Split Gemma 4 thinking output (``<|channel>thought ... <channel|>answer``)."""
    special = set(getattr(tok, "all_special_ids", []) or []) | stop_ids
    ids = list(token_ids)
    if finish_reason == "stop":
        while ids and ids[-1] in special:
            ids.pop()
    k = _find_sub(ids, channel_end_ids)
    if k < 0:
        raw = tok.decode(ids, skip_special_tokens=False)
        text = tok.decode(ids, skip_special_tokens=True).strip()
        opened = raw.lstrip().startswith("<|channel>thought") or text.startswith("thought\n") or text == "thought"
        if not opened:
            return "", text, None
        return text, "", False
    reasoning = tok.decode(ids[:k], skip_special_tokens=True)
    reasoning = re.sub(r"^\s*thought\s*\n?", "", reasoning).strip()
    answer = tok.decode(ids[k + len(channel_end_ids) :], skip_special_tokens=True).strip()
    return reasoning, answer, True


def gemma4_stop_ids(tok: Any, model_path: str) -> tuple[set[int], set[int]]:
    eos: set[int] = set()
    gc_path = Path(model_path) / "generation_config.json"
    if gc_path.is_file():
        e = json.loads(gc_path.read_text()).get("eos_token_id")
        if isinstance(e, list):
            eos.update(int(x) for x in e)
        elif e is not None:
            eos.add(int(e))
    else:
        try:
            from transformers import GenerationConfig

            gc = GenerationConfig.from_pretrained(model_path)
            e = getattr(gc, "eos_token_id", None)
            if isinstance(e, list):
                eos.update(int(x) for x in e)
            elif e is not None:
                eos.add(int(e))
        except Exception:
            pass
    if getattr(tok, "eos_token_id", None) is not None:
        eos.add(int(tok.eos_token_id))
    turn: set[int] = set()
    unk = getattr(tok, "unk_token_id", None)
    for t in ("<|turn>", "<start_of_turn>", "<|im_start|>"):
        try:
            tid = tok.convert_tokens_to_ids(t)
        except Exception:
            continue
        if isinstance(tid, int) and tid >= 0 and tid != unk:
            turn.add(tid)
    return eos | turn, turn


def check_code_api_health(base_url: str, timeout: float = 5.0) -> bool:
    health_url = re.sub(r"/test_program(?:_stdio)?$", "/health", base_url.strip())
    try:
        with urllib.request.urlopen(health_url, timeout=timeout) as resp:
            return resp.status == 200 and b"healthy" in resp.read()
    except Exception:
        return False


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_local_code_api(workers: int, log_path: Path) -> tuple[subprocess.Popen, str]:
    port = _pick_free_port()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "wb")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "prelude_rl_envs.code_api_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            str(workers),
            "--log-level",
            "warning",
        ],
        stdout=lf,
        stderr=subprocess.STDOUT,
        cwd="/tmp",
    )
    url = f"http://127.0.0.1:{port}/test_program"
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            tail = log_path.read_text(errors="replace")[-1500:]
            raise RuntimeError(f"Local code_api exited with code {proc.returncode}:\n{tail}")
        if check_code_api_health(url, timeout=2.0):
            return proc, url
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"Local code_api failed to become healthy on port {port} within 90s")


def out_schema() -> pa.Schema:
    return pa.schema(
        [
            ("unit_id", pa.int32()),
            ("uid", pa.string()),
            ("prompt_fp", pa.string()),
            ("source", pa.string()),
            ("verifier", pa.string()),
            ("original_dataset", pa.string()),
            ("prompt_tokens", pa.int32()),
            ("passed", pa.bool_()),
            ("first_pass_attempt", pa.int8()),
            ("attempts_used", pa.int8()),
            ("best_score", pa.float32()),
            ("n_truncated", pa.int8()),
            ("n_unclosed_think", pa.int8()),
            ("total_completion_tokens", pa.int32()),
            ("verif_error", pa.string()),
            ("attempt_details_json", pa.string()),
            ("sample_answer", pa.string()),
            ("sample_reasoning_tail", pa.string()),
        ]
    )


def _unit_result_files(results_dir: Path, unit_id: int) -> list[Path]:
    return sorted(results_dir.glob(f"unit_{unit_id:04d}__*.parquet"))


def _done_uids_for_unit(results_dir: Path, unit_id: int) -> set[str]:
    done: set[str] = set()
    for p in _unit_result_files(results_dir, unit_id):
        try:
            done.update(pq.read_table(p, columns=["uid"]).column("uid").to_pylist())
        except Exception:
            pass
    return done


def _flush_unit_rows(rows: list[dict[str, Any]], results_dir: Path, unit_id: int, tag: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"unit_{unit_id:04d}__{tag}"
    seq = len(list(results_dir.glob(f"{prefix}-*.parquet")))
    path = results_dir / f"{prefix}-{seq:05d}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=out_schema()), tmp, compression="zstd")
    os.replace(tmp, path)
    return path


def _write_heartbeat(claim_dir: Path, tag: str, unit_id: int, done_n: int, total_n: int) -> None:
    hb = claim_dir / "heartbeat.json"
    tmp = claim_dir / "heartbeat.json.tmp"
    try:
        tmp.write_text(json.dumps({"tag": tag, "unit_id": unit_id, "done": done_n, "total": total_n, "ts": time.time(), "pid": os.getpid()}))
        os.replace(tmp, hb)
    except OSError:
        pass


def _is_claim_stale(claim_dir: Path, stale_secs: float) -> bool:
    hb = claim_dir / "heartbeat.json"
    now = time.time()
    try:
        if hb.is_file():
            return (now - float(json.loads(hb.read_text()).get("ts", 0.0))) > stale_secs
        return (now - claim_dir.stat().st_mtime) > stale_secs
    except Exception:
        return False


def _try_claim_unit(claims_dir: Path, done_dir: Path, unit_id: int, tag: str, stale_secs: float) -> Path | None:
    if (done_dir / f"unit_{unit_id:04d}").exists():
        return None
    cdir = claims_dir / f"unit_{unit_id:04d}"
    try:
        os.mkdir(cdir)
        _write_heartbeat(cdir, tag, unit_id, 0, 0)
        if (done_dir / f"unit_{unit_id:04d}").exists():
            shutil.rmtree(cdir, ignore_errors=True)
            return None
        return cdir
    except FileExistsError:
        if _is_claim_stale(cdir, stale_secs):
            trash = claims_dir / f".stale_unit_{unit_id:04d}_{tag}_{int(time.time())}"
            try:
                os.rename(cdir, trash)
                shutil.rmtree(trash, ignore_errors=True)
            except OSError:
                return None
            try:
                os.mkdir(cdir)
                _write_heartbeat(cdir, tag, unit_id, 0, 0)
                if (done_dir / f"unit_{unit_id:04d}").exists():
                    shutil.rmtree(cdir, ignore_errors=True)
                    return None
                return cdir
            except FileExistsError:
                return None
        return None


def _decode_spec(row: dict[str, Any]) -> dict[str, Any]:
    v = str(row["verifier"])
    raw_gt = str(row["verifier_ground_truth"])
    if v == "math":
        try:
            gt = json.loads(raw_gt)
            gt = str(gt) if not isinstance(gt, (list, dict)) else raw_gt
        except json.JSONDecodeError:
            gt = raw_gt
    else:
        gt = json.loads(raw_gt)
    return {"verifier": v, "ground_truth": gt}


def verify_one(
    verif_spec: dict[str, Any],
    answer: str,
    finish_reason: str,
    think_closed: bool | None,
    ifeval_module: Any,
    code_api_url: str,
) -> dict[str, Any]:
    if not answer.strip():
        if finish_reason != "stop":
            detail = "truncated_in_think" if think_closed is False else "truncated_empty"
        elif think_closed is False:
            detail = "unclosed_think"
        else:
            detail = "empty_answer"
        return {"score": 0.0, "strict": 0, "detail": detail, "infra_retry": False, "fatal_data_error": None}
    try:
        score, strict_ok, detail = score_verifiable_spec(verif_spec, answer, module=ifeval_module)
        return {"score": float(score), "strict": int(strict_ok), "detail": str(detail), "infra_retry": False, "fatal_data_error": None}
    except CodeTestsError as err:
        return {"score": 0.0, "strict": 0, "detail": f"CodeTestsError:{str(err)[:160]}", "infra_retry": False, "fatal_data_error": f"CodeTestsError:{str(err)[:160]}"}
    except CodeApiError as err:
        return {"score": 0.0, "strict": 0, "detail": f"CodeApiError:{str(err)[:160]}", "infra_retry": True, "code_api_healthy": check_code_api_health(code_api_url), "fatal_data_error": None}
    except Exception as err:
        return {"score": 0.0, "strict": 0, "detail": f"verif_exc:{type(err).__name__}:{str(err)[:160]}", "infra_retry": False, "fatal_data_error": None}


@dataclasses.dataclass
class UnitState:
    unit_id: int
    claim_dir: Path
    total: int
    prior: int
    remaining: int
    finalized: int = 0
    passed: int = 0
    calls: int = 0
    out_toks: int = 0
    t0: float = dataclasses.field(default_factory=time.time)
    last_flush: float = dataclasses.field(default_factory=time.time)
    buf: list[dict[str, Any]] = dataclasses.field(default_factory=list)


def _parse_unit_ids(spec: str) -> set[int] | None:
    if not spec.strip():
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            out.update(range(int(lo_s), int(hi_s) + 1))
        else:
            out.add(int(part))
    return out


def _load_verifiable_rows(dataset: str, split: str, revision: str | None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    p = Path(dataset)
    if p.is_file() and p.suffix == ".parquet":
        ds = load_dataset("parquet", data_files={split: str(p)}, split=split)
    elif p.is_dir():
        files = sorted(str(f) for f in (p / "data").glob(f"{split}*.parquet")) or sorted(str(f) for f in p.glob(f"{split}*.parquet"))
        ds = load_dataset("parquet", data_files={split: files}, split=split)
    else:
        ds = load_dataset(dataset, split=split, revision=revision)
    return [r for r in ds if r.get("verifier") and r["verifier"] != "none"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=str, default="openeurollm/prelude-rl-environments")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--sources", type=str, default="", help="Optional comma-separated source filter")
    ap.add_argument("--verifiers", type=str, default="", help="Optional comma-separated verifier filter")
    ap.add_argument("--unit-ids", type=str, default="", help="Optional comma-separated unit IDs/ranges (e.g. '0-255')")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", type=str, default="google/gemma-4-31B-it")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--quantization", type=str, default="", help="Optional vLLM quantization (e.g. fp8, modelopt)")
    ap.add_argument("--kv-cache-dtype", type=str, default="auto", help="vLLM KV cache dtype (auto or fp8)")
    ap.add_argument("--max-model-len", type=int, default=20480)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-attempts", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=192)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--max-active-units", type=int, default=2)
    ap.add_argument("--verif-workers", type=int, default=8)
    ap.add_argument("--code-api-url", type=str, default="", help="Existing code_api URL; if empty, auto-starts locally")
    ap.add_argument("--code-api-workers", type=int, default=12)
    ap.add_argument("--flush-every", type=int, default=25)
    ap.add_argument("--flush-secs", type=float, default=90.0)
    ap.add_argument("--stale-claim-secs", type=float, default=900.0)
    ap.add_argument("--claim-order", choices=["sequential", "random"], default="random")
    ap.add_argument("--max-units", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--worker-tag", type=str, default="")
    args = ap.parse_args()

    tag = args.worker_tag.strip() or _worker_tag()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Start or verify code_api
    code_proc: subprocess.Popen | None = None
    code_api_url = args.code_api_url.strip() or os.environ.get("OELLM_CODE_API_URL", "").strip()
    if code_api_url:
        if not check_code_api_health(code_api_url, timeout=10.0):
            raise RuntimeError(f"code_api not healthy at {code_api_url}")
    else:
        code_proc, code_api_url = _start_local_code_api(args.code_api_workers, args.out_dir / "logs" / f"code_api.{tag}.log")
    os.environ["OELLM_CODE_API_URL"] = code_api_url
    os.environ.setdefault("OELLM_CODE_API_TIMEOUT", "12")
    os.environ.setdefault("OELLM_CODE_STDIO_TIMEOUT", "30")
    print(f"[{tag}] code_api healthy at {code_api_url}", flush=True)

    try:
        from prelude_rl_envs.IFEvalG import instructions_registry

        ensure_nltk_punkt()
        get_ifeval_registry()
        ifeval_module = SimpleNamespace(instructions_registry=instructions_registry)
        score_verifiable_spec({"verifier": "math", "ground_truth": "42"}, "\\boxed{42}", module=ifeval_module)
        score_verifiable_spec(
            {"verifier": "ifeval", "ground_truth": {"instruction_id": ["punctuation:no_comma"], "kwargs": [{}]}},
            "Clean English sentence.",
            module=ifeval_module,
        )

        allowed_units = _parse_unit_ids(args.unit_ids)
        src_filter = {s.strip() for s in args.sources.split(",") if s.strip()} or None
        ver_filter = {s.strip() for s in args.verifiers.split(",") if s.strip()} or None

        t_load = time.time()
        rows = _load_verifiable_rows(args.dataset, args.split, args.revision)
        by_unit: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for row in rows:
            if src_filter is not None and row["source"] not in src_filter:
                continue
            if ver_filter is not None and row["verifier"] not in ver_filter:
                continue
            uid_int = int(row.get("unit_id", 0))
            if uid_int < 0:
                uid_int = 0
            if allowed_units is not None and uid_int not in allowed_units:
                continue
            by_unit[uid_int].append(row)
        all_units = sorted(by_unit.keys())
        n_loaded = sum(len(v) for v in by_unit.values())
        print(f"[{tag}] Loaded {n_loaded:,} verifiable prompts across {len(all_units)} units in {time.time() - t_load:.1f}s", flush=True)

        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        hf_tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        stop_ids, turn_stops = gemma4_stop_ids(hf_tok, args.model_path)
        turn_stop_ids = sorted(turn_stops)
        channel_end_ids = hf_tok.encode("<channel|>", add_special_tokens=False)
        if not channel_end_ids:
            raise RuntimeError("Could not encode Gemma 4 <channel|> token")

        t_vllm = time.time()
        llm_kwargs: dict[str, Any] = dict(
            model=args.model_path,
            tokenizer=args.model_path,
            dtype="bfloat16",
            tensor_parallel_size=args.tp,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=True,
            limit_mm_per_prompt={"image": 0, "audio": 0},
            kv_cache_dtype=args.kv_cache_dtype,
            seed=0,
        )
        if args.quantization.strip():
            llm_kwargs["quantization"] = args.quantization.strip()
        llm = LLM(**llm_kwargs)
        signal.signal(signal.SIGTERM, _on_term)
        engine = llm.llm_engine
        print(f"[{tag}] vLLM {args.model_path} (TP={args.tp}, quant={args.quantization or 'auto'}, kv={args.kv_cache_dtype}) loaded in {time.time() - t_vllm:.1f}s", flush=True)

        results_dir = args.out_dir / "results"
        claims_dir = args.out_dir / "_claims"
        done_dir = args.out_dir / "_done"
        results_dir.mkdir(parents=True, exist_ok=True)
        claims_dir.mkdir(parents=True, exist_ok=True)
        done_dir.mkdir(parents=True, exist_ok=True)

        deadline = (time.time() + args.max_hours * 3600.0) if args.max_hours > 0 else None
        rng = random.Random(hash((tag, os.getpid(), time.time())))
        active_units: dict[int, UnitState] = {}
        pending: collections.deque[dict[str, Any]] = collections.deque()
        inflight_gen: dict[str, dict[str, Any]] = {}
        alias: dict[str, str] = {}
        inflight_verif: dict[concurrent.futures.Future, tuple[dict[str, Any], str, str, str, bool | None, int]] = {}

        units_claimed_total = 0
        units_finished_total = 0
        exhausted = False
        no_more_check_at = 0.0
        consecutive_code_api_errors = 0
        global_t0 = time.time()
        global_calls = 0
        global_out_toks = 0
        global_finalized = 0
        global_passed = 0
        last_hb = global_t0
        last_stat = global_t0
        last_stat_toks = 0

        def render_ids(row: dict[str, Any]) -> list[int]:
            if row.get("_ids") is None:
                msgs = row["messages"]
                if isinstance(msgs, str):
                    msgs = json.loads(msgs)
                txt = hf_tok.apply_chat_template(
                    [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                row["_ids"] = hf_tok(txt, add_special_tokens=False)["input_ids"]
            return row["_ids"]

        def flush_unit(us: UnitState, force: bool = False) -> None:
            now = time.time()
            if us.buf and (force or len(us.buf) >= args.flush_every or (now - us.last_flush) >= args.flush_secs):
                _flush_unit_rows(us.buf, results_dir, us.unit_id, tag)
                us.buf.clear()
                us.last_flush = now

        def complete_unit_if_done(us: UnitState) -> None:
            nonlocal units_finished_total
            if us.remaining > 0:
                return
            flush_unit(us, force=True)
            have = len(_done_uids_for_unit(results_dir, us.unit_id))
            el = max(1e-3, time.time() - us.t0)
            if have >= us.total:
                (done_dir / f"unit_{us.unit_id:04d}").write_text(f"{tag}\n")
                units_finished_total += 1
                print(
                    f"[{tag}] unit_{us.unit_id:04d} DONE ({have}/{us.total}, pass={us.passed}/{max(1, us.finalized)}="
                    f"{100 * us.passed / max(1, us.finalized):.1f}%, calls={us.calls}, {us.out_toks:,} tok in {el:.0f}s) "
                    f"| total_units_done={units_finished_total}",
                    flush=True,
                )
            shutil.rmtree(us.claim_dir, ignore_errors=True)
            active_units.pop(us.unit_id, None)

        def try_claim_more() -> None:
            nonlocal units_claimed_total, exhausted, no_more_check_at
            if STOPPING or (deadline is not None and time.time() >= deadline):
                return
            if exhausted and time.time() < no_more_check_at:
                return
            while len(active_units) < args.max_active_units and len(pending) < args.window:
                if args.max_units > 0 and units_claimed_total >= args.max_units:
                    return
                scan = list(all_units)
                if args.claim_order == "random":
                    rng.shuffle(scan)
                claimed_id = None
                cdir = None
                for uid_i in scan:
                    if uid_i in active_units:
                        continue
                    cdir = _try_claim_unit(claims_dir, done_dir, uid_i, tag, args.stale_claim_secs)
                    if cdir is not None:
                        claimed_id = uid_i
                        break
                if claimed_id is None or cdir is None:
                    exhausted = True
                    no_more_check_at = time.time() + 15.0
                    return
                exhausted = False
                unit_rows = by_unit[claimed_id]
                already = _done_uids_for_unit(results_dir, claimed_id)
                todo = [r for r in unit_rows if r["id"] not in already]
                if not todo:
                    (done_dir / f"unit_{claimed_id:04d}").write_text(f"{tag}\n")
                    shutil.rmtree(cdir, ignore_errors=True)
                    continue
                units_claimed_total += 1
                us = UnitState(unit_id=claimed_id, claim_dir=cdir, total=len(unit_rows), prior=len(unit_rows) - len(todo), remaining=len(todo))
                active_units[claimed_id] = us
                for r in todo:
                    r["_spec"] = _decode_spec(r)
                    r["_ids"] = None
                    pending.append({"unit_id": claimed_id, "row": r, "attempt": 0, "history": [], "last_answer": "", "last_reasoning": "", "infra_retries": 0})
                print(f"[{tag}] Claimed unit_{claimed_id:04d} ({len(todo)}/{len(unit_rows)} todo)", flush=True)

        def finalize_item(st: dict[str, Any], passed: bool, first_pass: int, verif_err: str) -> None:
            nonlocal global_finalized, global_passed
            us = active_units[st["unit_id"]]
            hist = st["history"]
            ans_cap = 4000 if passed else 8000
            row = st["row"]
            rec = {
                "unit_id": int(st["unit_id"]),
                "uid": str(row["id"]),
                "prompt_fp": str(row["prompt_fp"]),
                "source": str(row["source"]),
                "verifier": str(row["verifier"]),
                "original_dataset": str(row["original_dataset"]),
                "prompt_tokens": int(len(row.get("_ids") or [])),
                "passed": bool(passed),
                "first_pass_attempt": int(first_pass),
                "attempts_used": int(len(hist)),
                "best_score": float(max((float(h["score"]) for h in hist), default=0.0)),
                "n_truncated": int(sum(1 for h in hist if h["finish_reason"] != "stop")),
                "n_unclosed_think": int(sum(1 for h in hist if h["think_closed"] is False)),
                "total_completion_tokens": int(sum(int(h["comp_tokens"]) for h in hist)),
                "verif_error": str(verif_err),
                "attempt_details_json": json.dumps(hist, ensure_ascii=False),
                "sample_answer": (st["last_answer"][:ans_cap] if st["last_answer"] else ""),
                "sample_reasoning_tail": ("" if passed else (st["last_reasoning"][-1500:] if st["last_reasoning"] else "")),
            }
            us.buf.append(rec)
            us.remaining -= 1
            us.finalized += 1
            global_finalized += 1
            if passed:
                us.passed += 1
                global_passed += 1
            flush_unit(us, force=False)
            complete_unit_if_done(us)

        def drain_verifs() -> None:
            nonlocal consecutive_code_api_errors
            done_futs = [f for f in inflight_verif if f.done()]
            for f in done_futs:
                st, answer, reasoning, finish_reason, think_closed, comp_toks = inflight_verif.pop(f)
                res = f.result()
                if res.get("infra_retry"):
                    consecutive_code_api_errors += 1
                    if consecutive_code_api_errors >= 10 and not res.get("code_api_healthy", True):
                        raise RuntimeError(f"Local code_api appears dead: {res['detail']}")
                    if st["infra_retries"] < 2:
                        st["infra_retries"] += 1
                        pending.appendleft(st)
                        continue
                else:
                    consecutive_code_api_errors = 0

                st["attempt"] += 1
                st["last_answer"] = answer
                st["last_reasoning"] = reasoning
                st["history"].append(
                    {
                        "a": st["attempt"],
                        "score": round(float(res["score"]), 4),
                        "strict": int(res["strict"]),
                        "detail": res["detail"],
                        "finish_reason": finish_reason,
                        "think_closed": think_closed,
                        "comp_tokens": comp_toks,
                    }
                )
                if res["strict"] == 1:
                    finalize_item(st, True, st["attempt"], "")
                elif res.get("fatal_data_error"):
                    finalize_item(st, False, 0, str(res["fatal_data_error"]))
                elif st["attempt"] >= args.max_attempts:
                    finalize_item(st, False, 0, str(res["detail"]) if res.get("infra_retry") else "")
                else:
                    pending.appendleft(st)

        def feed() -> None:
            while pending and len(inflight_gen) < args.window:
                st = pending.popleft()
                row = st["row"]
                ids = render_ids(row)
                avail = args.max_model_len - len(ids) - 16
                if avail <= 64:
                    finalize_item(st, False, 0, f"prompt_too_long:{len(ids)}")
                    continue
                mt = min(args.max_tokens, avail)
                attempt = st["attempt"] + 1
                sp = SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=mt,
                    seed=_attempt_seed(str(row["id"]), attempt + 100 * st["infra_retries"]),
                    stop_token_ids=turn_stop_ids,
                    skip_special_tokens=False,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                )
                req_id = f"u{st['unit_id']:04d}#{row['id']}#a{attempt}#r{st['infra_retries']}"
                actual_id = engine.add_request(req_id, TokensPrompt(prompt_token_ids=ids), sp)
                if actual_id is not None and actual_id != req_id:
                    alias[actual_id] = req_id
                inflight_gen[req_id] = st

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.verif_workers) as verif_pool:
                while True:
                    if STOPPING:
                        drain_verifs()
                        for us in list(active_units.values()):
                            flush_unit(us, force=True)
                            shutil.rmtree(us.claim_dir, ignore_errors=True)
                        print(f"[{tag}] SIGTERM flushed cleanly: {global_finalized} finalized, {units_finished_total} units done.", flush=True)
                        break

                    drain_verifs()
                    try_claim_more()
                    feed()

                    now = time.time()
                    if now - last_hb >= 30.0:
                        for us in list(active_units.values()):
                            _write_heartbeat(us.claim_dir, tag, us.unit_id, us.prior + us.finalized, us.total)
                            flush_unit(us, force=False)
                        last_hb = now
                    if now - last_stat >= 120.0:
                        el = max(1e-3, now - global_t0)
                        inst_tps = (global_out_toks - last_stat_toks) / max(1e-3, now - last_stat)
                        last_stat_toks = global_out_toks
                        n_done_global = len(list(done_dir.glob("unit_*")))
                        print(
                            f"[{tag}] STATUS {el:.0f}s | finalized={global_finalized} "
                            f"(pass={100 * global_passed / max(1, global_finalized):.1f}%) | "
                            f"calls={global_calls} (cum {global_out_toks / el:.0f}, inst {inst_tps:.0f} out tok/s) | "
                            f"units_done={n_done_global}/{len(all_units)}",
                            flush=True,
                        )
                        last_stat = now

                    if not pending and not inflight_gen and not inflight_verif and not engine.has_unfinished_requests():
                        if not active_units:
                            break
                        for us in list(active_units.values()):
                            complete_unit_if_done(us)
                        if not active_units:
                            break

                    if inflight_gen or engine.has_unfinished_requests():
                        for o in engine.step():
                            if not o.finished:
                                continue
                            req_id = o.request_id if o.request_id in inflight_gen else alias.pop(o.request_id, None)
                            st = inflight_gen.pop(req_id)
                            comp = o.outputs[0]
                            tids = list(comp.token_ids)
                            global_calls += 1
                            global_out_toks += len(tids)
                            us = active_units[st["unit_id"]]
                            us.calls += 1
                            us.out_toks += len(tids)
                            reasoning, answer, think_closed = split_gemma4_thinking(
                                hf_tok, tids, comp.finish_reason, stop_ids, channel_end_ids
                            )
                            fut = verif_pool.submit(
                                verify_one, st["row"]["_spec"], answer, comp.finish_reason, think_closed, ifeval_module, code_api_url
                            )
                            inflight_verif[fut] = (st, answer, reasoning, comp.finish_reason, think_closed, len(tids))
                    elif inflight_verif:
                        concurrent.futures.wait(list(inflight_verif.keys()), timeout=0.05, return_when=concurrent.futures.FIRST_COMPLETED)
        finally:
            for us in list(active_units.values()):
                try:
                    flush_unit(us, force=True)
                except Exception:
                    pass
                shutil.rmtree(us.claim_dir, ignore_errors=True)
    finally:
        if code_proc is not None and code_proc.poll() is None:
            code_proc.terminate()
            try:
                code_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                code_proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
