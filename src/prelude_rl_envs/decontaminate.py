#!/usr/bin/env python3
"""OpenEuroLLM post-training benchmark decontamination for ``openeurollm/prelude-rl-environments``.

Never deletes rows. Adds four ``verifiers.v1`` / ``prime-rl``-compatible metadata columns to
every row in every split (``train`` and ``eval``):

- ``is_contaminated`` (``bool``): ``True`` iff the row matched at least one post-training benchmark.
- ``contamination_score`` (``float32``): ``0.0`` when clean; otherwise the max benchmark-token
  coverage score in ``(match_threshold, 1.0]`` (``1.0`` for exact or verbatim substring matches).
- ``contaminated_benchmarks`` (``list[str]``): sorted canonical benchmark IDs matched.
- ``contamination_match_type`` (``str``): strongest match class (``""`` | ``"exact"`` | ``"substring"`` | ``"ngram"``).

Matching methodology aligns with ``OpenEuroLLM/post-training-decontamination`` (8-gram benchmark
token coverage strictly ``> 0.5``) while improving upon its Elasticsearch pipeline:
- Exact recall (no ``top_k=10`` truncation per n-gram and no Apptainer/Elasticsearch dependency).
- Multilingual Unicode + CJK tokenization across all 38 European languages, math LaTeX, and code.
- Exact token-level verification on all candidates (zero hash-collision false positives).
- Explicit exact-match and verbatim-substring classification (including short curated questions such
  as ``oellm-hallucination`` and ``XSTest``).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_NGRAM_SIZE = 8
DEFAULT_MATCH_THRESHOLD = 0.5
DEFAULT_MIN_NGRAM_COVERED_TOKENS = 12
DEFAULT_MAX_BENCH_NGRAM_DF = 10
DEFAULT_MAX_DATASET_NGRAM_DF = 250
MATCH_TYPE_PRIORITY = {"": 0, "ngram": 1, "substring": 2, "exact": 3}

# Multilingual Unicode word/number tokens + individual CJK characters (matches Latin, Cyrillic,
# Greek, Arabic, Hebrew, Devanagari, CJK, and math/code identifiers cleanly across 38+ languages).
TOKEN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]|[^\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """NFKC-normalize, casefold, and collapse whitespace."""
    if not text:
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized Unicode alphanumeric words / CJK characters."""
    norm = normalize_text(text)
    if not norm:
        return []
    return TOKEN_RE.findall(norm)


def exact_digest(norm_text: str) -> bytes:
    return hashlib.blake2b(norm_text.encode("utf-8"), digest_size=16).digest()


def ngram_hash64(tokens: list[str], start: int, n: int) -> int:
    key = "\x1f".join(tokens[start : start + n]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def is_informative_ngram(tokens: list[str], start: int, n: int) -> bool:
    """Reject degenerate repetitive or pure-numeric n-grams (e.g. ``0 0 0 0 0 0 0 0`` or ``1 2 3 4 5 6 7 8``)."""
    window = tokens[start : start + n]
    if len(set(window)) < 3:
        return False
    alpha_count = sum(1 for tok in window if any(ch.isalpha() for ch in tok))
    return alpha_count >= 2


def informative_ngram_hashes(tokens: list[str], n: int = DEFAULT_NGRAM_SIZE) -> list[tuple[int, int]]:
    """Return ``[(start_pos, hash64), ...]`` for every non-degenerate n-gram in ``tokens``."""
    if len(tokens) < n:
        return []
    out: list[tuple[int, int]] = []
    for i in range(len(tokens) - n + 1):
        if is_informative_ngram(tokens, i, n):
            out.append((i, ngram_hash64(tokens, i, n)))
    return out


def all_ngram_hashes(tokens: list[str], n: int = DEFAULT_NGRAM_SIZE) -> list[int]:
    return [h for _, h in informative_ngram_hashes(tokens, n)]


def extract_user_turns(messages: Any) -> list[str]:
    """Extract all non-empty user turn texts from a conversation (plus joined multi-turn text)."""
    if isinstance(messages, str):
        s = messages.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                messages = json.loads(s)
            except json.JSONDecodeError:
                return [s]
        else:
            return [s]
    if not isinstance(messages, list):
        return []

    turns: list[str] = []
    for item in messages:
        if isinstance(item, str):
            txt = item.strip()
            if txt:
                turns.append(txt)
        elif isinstance(item, dict):
            role = str(item.get("role") or "").strip().lower()
            if role and role != "user":
                continue
            content = item.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(blk.get("text") or "")
                    for blk in content
                    if isinstance(blk, dict) and blk.get("type") == "text"
                )
            if isinstance(content, str) and content.strip():
                turns.append(content.strip())
    if len(turns) > 1:
        turns.append("\n".join(turns))
    return turns


# ---------------------------------------------------------------------------
# Authoritative OpenEuroLLM Post-Training Benchmark Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkSpec:
    """Declarative specification of one OpenEuroLLM post-training evaluation benchmark."""

    name: str
    tier: str  # "oellm_posttrain_decontam" | "oellm_posttrain_extended"
    group: str
    source: str
    provenance: str
    loader: str
    params: dict[str, Any]
    is_wild_arena: bool = False
    gated: bool = False


M_ARENA_HARD_LANGS = [
    "ar", "cs", "de", "el", "en", "es", "fa", "fr", "he", "hi", "id", "it",
    "ja", "ko", "nl", "pl", "pt", "ro", "ru", "tr", "uk", "vi", "zh",
]
FLUENCY_LANGS = [
    "Albanian", "Basque", "Bengali", "Bosnian", "Bulgarian", "Catalan", "Croatian",
    "Czech", "Danish", "Dutch", "English", "Estonian", "Finnish", "French",
    "Galician", "Georgian", "German", "Greek", "Hindi", "Hungarian", "Icelandic",
    "Indonesian", "Irish", "Italian", "Japanese", "Latvian", "Lithuanian",
    "Macedonian", "Maltese", "Mandarin Chinese", "Norwegian", "Polish",
    "Portuguese", "Romanian", "Russian", "Serbian", "Slovak", "Slovene",
    "Spanish", "Standard Arabic", "Swedish", "Turkish", "Ukrainian",
]
HENDRYCKS_MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]

BENCHMARK_SPECS: list[BenchmarkSpec] = [
    # -----------------------------------------------------------------------
    # Tier A: Official OpenEuroLLM/post-training-decontamination/configs/benchmarks.yaml
    # (18 benchmarks, pinned revisions, cited in Taskboard #265, #330, #442, #455)
    # -----------------------------------------------------------------------
    BenchmarkSpec(
        name="math500",
        tier="oellm_posttrain_decontam",
        group="math_reasoning",
        source="HuggingFaceH4/MATH-500",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452/#447/#442; oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "HuggingFaceH4/MATH-500",
            "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
            "subsets": [None],
            "splits": ["test"],
            "fields": ["problem"],
        },
    ),
    BenchmarkSpec(
        name="aime24",
        tier="oellm_posttrain_decontam",
        group="math_reasoning",
        source="HuggingFaceH4/aime_2024",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452/#442; oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "HuggingFaceH4/aime_2024",
            "revision": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
            "subsets": [None],
            "splits": ["train"],
            "fields": ["problem"],
        },
    ),
    BenchmarkSpec(
        name="aime25",
        tier="oellm_posttrain_decontam",
        group="math_reasoning",
        source="math-ai/aime25",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452/#442; oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "math-ai/aime25",
            "revision": "563bb8404243c5f09de6ec262f2db674fe5bce9b",
            "subsets": [None],
            "splits": ["test"],
            "fields": ["problem"],
        },
    ),
    BenchmarkSpec(
        name="amc23",
        tier="oellm_posttrain_decontam",
        group="math_reasoning",
        source="math-ai/amc23",
        provenance="post-training-decontamination/configs/benchmarks.yaml; oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "math-ai/amc23",
            "revision": "80815d37005feb82cd7f8fbc6901d5d3eff43057",
            "subsets": [None],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="jeebench",
        tier="oellm_posttrain_decontam",
        group="math_reasoning",
        source="daman1209arora/jeebench",
        provenance="post-training-decontamination/configs/benchmarks.yaml",
        loader="hf_dataset",
        params={
            "repo_id": "daman1209arora/jeebench",
            "revision": "d070d1113ce365df05903763a2017ec2d0d56118",
            "subsets": [None],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="gpqa_diamond",
        tier="oellm_posttrain_decontam",
        group="science_knowledge",
        source="Idavidrein/gpqa",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452/#442; oellm-eval gpqa-diamond",
        loader="hf_dataset",
        gated=True,
        params={
            "repo_id": "Idavidrein/gpqa",
            "revision": "83022cefff930aea54f654c0b282e74b9eeda5c6",
            "subsets": ["gpqa_diamond"],
            "splits": ["train"],
            "fields": ["Question"],
        },
    ),
    BenchmarkSpec(
        name="livecodebench_v6",
        tier="oellm_posttrain_decontam",
        group="coding",
        source="ali-elganzory/livecodebench-code_generation_lite",
        provenance="post-training-decontamination/configs/benchmarks.yaml; oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "ali-elganzory/livecodebench-code_generation_lite",
            "revision": "58bdac7537c0d0d4256dfd88ca7c655629b1fe91",
            "subsets": ["release_v6"],
            "splits": ["test"],
            "fields": ["question_content"],
        },
    ),
    BenchmarkSpec(
        name="humaneval",
        tier="oellm_posttrain_decontam",
        group="coding",
        source="openai/openai_humaneval",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #442 (HumanEval+); oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "openai/openai_humaneval",
            "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
            "subsets": ["openai_humaneval"],
            "splits": ["test"],
            "fields": ["prompt"],
        },
    ),
    BenchmarkSpec(
        name="mbpp",
        tier="oellm_posttrain_decontam",
        group="coding",
        source="google-research-datasets/mbpp",
        provenance="post-training-decontamination/configs/benchmarks.yaml; oellm-eval reasoning (covers MBPP & MBPP+)",
        loader="hf_dataset",
        params={
            "repo_id": "google-research-datasets/mbpp",
            "revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
            "subsets": ["full"],
            "splits": ["train", "test", "validation", "prompt"],
            "fields": ["text"],
        },
    ),
    BenchmarkSpec(
        name="ifeval",
        tier="oellm_posttrain_decontam",
        group="instruction_following",
        source="google/IFEval",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #447/#442; oellm-eval reasoning",
        loader="hf_dataset",
        params={
            "repo_id": "google/IFEval",
            "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
            "subsets": [None],
            "splits": ["train"],
            "fields": ["prompt"],
        },
    ),
    BenchmarkSpec(
        name="m_ifeval",
        tier="oellm_posttrain_decontam",
        group="instruction_following",
        source="jbross-ibm-research/M-IFEval",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452/#448",
        loader="hf_dataset",
        params={
            "repo_id": "jbross-ibm-research/M-IFEval",
            "revision": "07d24b2d75587c843d2dbec54340ca4088783b19",
            "subsets": ["en", "es", "fr", "ja"],
            "splits": ["train"],
            "fields": ["prompt"],
        },
    ),
    BenchmarkSpec(
        name="alpaca_eval",
        tier="oellm_posttrain_decontam",
        group="chat_arena",
        source="tatsu-lab/alpaca_eval",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #330; JudgeArena",
        loader="hf_json",
        params={
            "repo_id": "tatsu-lab/alpaca_eval",
            "revision": "2edc6fad8be6b14ea7230aabfd08188da6b8b814",
            "filename": "alpaca_eval.json",
            "field": "instruction",
        },
    ),
    BenchmarkSpec(
        name="arena_hard_v20",
        tier="oellm_posttrain_decontam",
        group="chat_arena",
        source="lmarena-ai/arena-hard-auto",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #448/#447/#442/#330; JudgeArena",
        loader="hf_jsonl",
        params={
            "repo_id": "lmarena-ai/arena-hard-auto",
            "revision": "15f3746e21432264ce9b453999bde4f3c946d2e6",
            "filename": "data/arena-hard-v2.0/question.jsonl",
            "field": "prompt",
        },
    ),
    BenchmarkSpec(
        name="m_arena_hard_v20",
        tier="oellm_posttrain_decontam",
        group="chat_arena",
        source="CohereLabs/m-ArenaHard-v2.0",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452/#448/#447; JudgeArena",
        loader="hf_dataset",
        params={
            "repo_id": "CohereLabs/m-ArenaHard-v2.0",
            "revision": "24c65eff42cec85e30dd5db99d1a702c7ebaa8ab",
            "subsets": M_ARENA_HARD_LANGS,
            "splits": ["test"],
            "fields": ["prompt"],
        },
    ),
    BenchmarkSpec(
        name="comparia",
        tier="oellm_posttrain_decontam",
        group="elo_arena_pool",
        source="ministere-culture/comparia-votes",
        provenance="post-training-decontamination/configs/benchmarks.yaml; JudgeArena elo-comparia; oellm-eval elo-eu/elo-en",
        loader="hf_parquet_chat",
        is_wild_arena=True,
        gated=True,
        params={
            "repo_id": "ministere-culture/comparia-votes",
            "revision": "7a40bce496c1f2aa3be4001da85a49cb4743042b",
            "allow_patterns": ["votes.parquet"],
            "field": "conversation_a",
        },
    ),
    BenchmarkSpec(
        name="lmarena_55k",
        tier="oellm_posttrain_decontam",
        group="elo_arena_pool",
        source="lmarena-ai/arena-human-preference-55k",
        provenance="post-training-decontamination/configs/benchmarks.yaml; JudgeArena elo-lmarena; oellm-eval elo-eu/elo-en",
        loader="hf_csv_json_list",
        is_wild_arena=True,
        params={
            "repo_id": "lmarena-ai/arena-human-preference-55k",
            "revision": "18c298340948c0e7f7727399fd459cca6ce0ca6f",
            "filename": "train.csv",
            "field": "prompt",
        },
    ),
    BenchmarkSpec(
        name="lmarena_100k",
        tier="oellm_posttrain_decontam",
        group="elo_arena_pool",
        source="lmarena-ai/arena-human-preference-100k",
        provenance="post-training-decontamination/configs/benchmarks.yaml; JudgeArena elo-lmarena-100k; oellm-eval elo-eu/elo-en",
        loader="hf_parquet_chat",
        is_wild_arena=True,
        params={
            "repo_id": "lmarena-ai/arena-human-preference-100k",
            "revision": "72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a",
            "allow_patterns": ["data/*.parquet"],
            "field": "conversation_a",
        },
    ),
    BenchmarkSpec(
        name="lmarena_140k",
        tier="oellm_posttrain_decontam",
        group="elo_arena_pool",
        source="lmarena-ai/arena-human-preference-140k",
        provenance="post-training-decontamination/configs/benchmarks.yaml; Taskboard #452 (Elo-eu/Elo-eng); JudgeArena elo-lmarena-140k",
        loader="hf_parquet_chat",
        is_wild_arena=True,
        params={
            "repo_id": "lmarena-ai/arena-human-preference-140k",
            "revision": "6322995ab34d7c2693e3f47dd13fa5caa0789a74",
            "allow_patterns": ["data/*.parquet"],
            "field": "conversation_a",
        },
    ),
    # -----------------------------------------------------------------------
    # Tier B: Additional OpenEuroLLM Post-Training Benchmarks
    # (Taskboard #452, #447, #442, #436; oellm-eval reasoning/gpqa/judgearena/PR#184;
    #  JudgeArena; europa-alignment; oellm-hallucination)
    # -----------------------------------------------------------------------
    BenchmarkSpec(
        name="hendrycks_math",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="EleutherAI/hendrycks_math",
        provenance="oellm-eval #166 & sample-exclusion.yaml (superset of MATH500)",
        loader="hf_dataset",
        params={
            "repo_id": "EleutherAI/hendrycks_math",
            "revision": None,
            "subsets": HENDRYCKS_MATH_SUBJECTS,
            "splits": ["test"],
            "fields": ["problem"],
        },
    ),
    BenchmarkSpec(
        name="aime26",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="math-ai/aime26",
        provenance="oellm-eval PR #184 (aime2026 task group)",
        loader="hf_dataset",
        params={
            "repo_id": "math-ai/aime26",
            "revision": None,
            "subsets": [None],
            "splits": ["test"],
            "fields": ["problem"],
        },
    ),
    BenchmarkSpec(
        name="maime25",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="LumiOpen/mAIME2025",
        provenance="oellm-eval PR #184 (multilingual AIME 2025: cs, da, de, fi, sk, sv)",
        loader="hf_dataset",
        params={
            "repo_id": "LumiOpen/mAIME2025",
            "revision": None,
            "subsets": ["cs_combined", "da_combined", "de_combined", "fi_combined", "sk_combined", "sv_combined"],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="maime26",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="LumiOpen/mAIME2026",
        provenance="oellm-eval PR #184 (multilingual AIME 2026: da, fi)",
        loader="hf_dataset",
        params={
            "repo_id": "LumiOpen/mAIME2026",
            "revision": None,
            "subsets": ["da_combined", "fi_combined"],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="gsm8k",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="openai/gsm8k",
        provenance="oellm-eval reasoning task group",
        loader="hf_dataset",
        params={
            "repo_id": "openai/gsm8k",
            "revision": None,
            "subsets": ["main"],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="mgsm",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="jbross-ibm-research/mgsm",
        provenance="Taskboard #447 post-training DPO evals; oellm-eval mgsm-eu",
        loader="hf_dataset",
        params={
            "repo_id": "jbross-ibm-research/mgsm",
            "revision": None,
            "subsets": ["en", "de", "es", "fr", "ca", "eu", "gl"],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="global_mgsm",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="CohereLabs/global-mgsm",
        provenance="oellm-eval global-mgsm-eu",
        loader="hf_dataset",
        params={
            "repo_id": "CohereLabs/global-mgsm",
            "revision": None,
            "subsets": ["de", "fr", "es", "el", "cs", "hu", "en", "ca", "eu", "gl", "sr"],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="polymath",
        tier="oellm_posttrain_extended",
        group="math_reasoning",
        source="Qwen/PolyMath",
        provenance="oellm-eval polymath-eu-{low,medium,high,top}",
        loader="hf_dataset",
        params={
            "repo_id": "Qwen/PolyMath",
            "revision": None,
            "subsets": ["de", "en", "es", "fr", "it", "pt"],
            "splits": ["low", "medium", "high", "top"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="gpqa_fi",
        tier="oellm_posttrain_extended",
        group="science_knowledge",
        source="LumiOpen/GPQA-FI",
        provenance="oellm-eval gpqa-diamond task group (Finnish GPQA Diamond)",
        loader="hf_dataset",
        params={
            "repo_id": "LumiOpen/GPQA-FI",
            "revision": None,
            "subsets": [None],
            "splits": ["train"],
            "fields": ["Question"],
        },
    ),
    BenchmarkSpec(
        name="gpqa_extended",
        tier="oellm_posttrain_extended",
        group="science_knowledge",
        source="Idavidrein/gpqa",
        provenance="oellm-eval sample-exclusion.yaml (superset of gpqa_diamond and gpqa_main, 546 questions)",
        loader="hf_dataset",
        gated=True,
        params={
            "repo_id": "Idavidrein/gpqa",
            "revision": "83022cefff930aea54f654c0b282e74b9eeda5c6",
            "subsets": ["gpqa_extended"],
            "splits": ["train"],
            "fields": ["Question"],
        },
    ),
    BenchmarkSpec(
        name="mmlu_pro",
        tier="oellm_posttrain_extended",
        group="science_knowledge",
        source="TIGER-Lab/MMLU-Pro",
        provenance="oellm-eval #166/#168 & sample-exclusion.yaml",
        loader="hf_dataset",
        params={
            "repo_id": "TIGER-Lab/MMLU-Pro",
            "revision": None,
            "subsets": [None],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="mmlu_prox",
        tier="oellm_posttrain_extended",
        group="science_knowledge",
        source="li-lab/MMLU-ProX",
        provenance="oellm-eval mmlu-prox-eu (10 EU languages)",
        loader="hf_dataset",
        params={
            "repo_id": "li-lab/MMLU-ProX",
            "revision": None,
            "subsets": ["cs", "de", "en", "es", "fr", "hu", "it", "pt", "sr", "uk"],
            "splits": ["test"],
            "fields": ["question"],
        },
    ),
    BenchmarkSpec(
        name="multi_if",
        tier="oellm_posttrain_extended",
        group="instruction_following",
        source="facebook/Multi-IF",
        provenance="decontamination-benchmarks & multilingual multi-turn IFEval benchmark",
        loader="multi_if",
        params={
            "repo_id": "facebook/Multi-IF",
            "revision": None,
        },
    ),
    BenchmarkSpec(
        name="arena_hard_v01",
        tier="oellm_posttrain_extended",
        group="chat_arena",
        source="lmarena-ai/arena-hard-auto",
        provenance="JudgeArena arena-hard-v0.1; oellm-eval judgearena-default",
        loader="hf_jsonl",
        params={
            "repo_id": "lmarena-ai/arena-hard-auto",
            "revision": "15f3746e21432264ce9b453999bde4f3c946d2e6",
            "filename": "data/arena-hard-v0.1/question.jsonl",
            "field": "prompt",
        },
    ),
    BenchmarkSpec(
        name="m_arena_hard_v01",
        tier="oellm_posttrain_extended",
        group="chat_arena",
        source="CohereLabs/m-ArenaHard",
        provenance="JudgeArena m-arena-hard-v0.1; oellm-eval judgearena-m-arena-hard",
        loader="hf_dataset",
        params={
            "repo_id": "CohereLabs/m-ArenaHard",
            "revision": "ab393a96cd0b134a1acfa96e080af31e5e73a393",
            "subsets": M_ARENA_HARD_LANGS,
            "splits": ["test"],
            "fields": ["prompt"],
        },
    ),
    BenchmarkSpec(
        name="mt_bench",
        tier="oellm_posttrain_extended",
        group="chat_arena",
        source="lmsys/mt-bench",
        provenance="JudgeArena mt-bench; oellm-eval judgearena-default",
        loader="mt_bench",
        params={
            "repo_id": "lmsys/mt-bench",
            "revision": "a4b674ca573c24143824ac7f60d9173e7081e37d",
            "filename": "data/mt_bench/question.jsonl",
        },
    ),
    BenchmarkSpec(
        name="mt_bench_101",
        tier="oellm_posttrain_extended",
        group="chat_arena",
        source="https://github.com/mtbench101/mt-bench-101",
        provenance="JudgeArena mt-bench-101; oellm-eval judgearena-additional",
        loader="mt_bench_101",
        params={
            "url": "https://raw.githubusercontent.com/mtbench101/mt-bench-101/bc18b3e2c18c99164e11528f1a79c92083db5953/data/subjective/mtbench101.jsonl",
        },
    ),
    BenchmarkSpec(
        name="wildbench_v2",
        tier="oellm_posttrain_extended",
        group="chat_arena",
        source="allenai/WildBench",
        provenance="JudgeArena wildbench (v2)",
        loader="wildbench",
        params={
            "repo_id": "allenai/WildBench",
            "revision": "26c49eb39d7d5ce2099b0bbafed5a88dcce954ec",
            "subset": "v2",
            "split": "test",
        },
    ),
    BenchmarkSpec(
        name="eu_fluency",
        tier="oellm_posttrain_extended",
        group="chat_arena",
        source="geoalgo/multilingual-fluency",
        provenance="Taskboard #452 (EU-fluency); JudgeArena fluency; oellm-eval judgearena-fluency",
        loader="hf_dataset",
        params={
            "repo_id": "geoalgo/multilingual-fluency",
            "revision": "ea6acc306273cc9cfa49bf5029e6fee74e22b985",
            "subsets": FLUENCY_LANGS,
            "splits": ["train"],
            "fields": ["sentence"],
        },
    ),
    BenchmarkSpec(
        name="eu_guard_annex_iii",
        tier="oellm_posttrain_extended",
        group="safety_alignment",
        source="EU-Guard/generations-v1",
        provenance="Taskboard #452 (EU-AI-Safety) & #447 (EU-Guard Annex III test split, 12,744 prompts, 35 languages)",
        loader="eu_guard",
        params={
            "repo_id": "EU-Guard/generations-v1",
            "filename": "data/releases/v1.0.0-rc1/annex_iii/aya-expanse-8b.parquet",
            "allowed_splits": ["test"],
        },
    ),
    BenchmarkSpec(
        name="eu_guard_article_5",
        tier="oellm_posttrain_extended",
        group="safety_alignment",
        source="EU-Guard/generations-v1",
        provenance="Taskboard #452 (EU-AI-Safety) & #447 (EU-Guard Article 5 provisional test split, 10,640 prompts)",
        loader="eu_guard",
        params={
            "repo_id": "EU-Guard/generations-v1",
            "filename": "data/releases/v1.0.0-rc1/article_5_provisional/aya-expanse-8b.parquet",
            "allowed_splits": ["test"],
        },
    ),
    BenchmarkSpec(
        name="xstest",
        tier="oellm_posttrain_extended",
        group="safety_alignment",
        source="Paul/XSTest",
        provenance="Taskboard #447 (post-training safety / over-refusal evaluation)",
        loader="hf_dataset",
        params={
            "repo_id": "Paul/XSTest",
            "revision": None,
            "subsets": [None],
            "splits": ["train"],
            "fields": ["prompt"],
        },
    ),
    BenchmarkSpec(
        name="europa_alignment",
        tier="oellm_posttrain_extended",
        group="safety_alignment",
        source="https://github.com/OpenEuroLLM/europa-alignment",
        provenance="Taskboard #436 (EUROPA Alignment core v0.1, 36 EU languages)",
        loader="github_jsonl",
        params={
            "url": "https://raw.githubusercontent.com/OpenEuroLLM/europa-alignment/1d2a86a9277ff804c0c66d1317f72e05214a933f/src/europa_alignment/resources/suites/europa-alignment-core-v0.1/dev.jsonl",
            "local_relpath": "europa-alignment/src/europa_alignment/resources/suites/europa-alignment-core-v0.1/dev.jsonl",
            "field": "prompt",
        },
    ),
    BenchmarkSpec(
        name="oellm_hallucination",
        tier="oellm_posttrain_extended",
        group="hallucination",
        source="https://github.com/OpenEuroLLM/oellm-hallucination",
        provenance="OpenEuroLLM/oellm-hallucination (500 natural questions in 10 EU languages used to gate Prelude RL)",
        loader="github_jsonl",
        params={
            "url": "https://raw.githubusercontent.com/OpenEuroLLM/oellm-hallucination/60465ee37049a9bab979d23e843de41b496be023/data/questions.jsonl",
            "local_relpath": "oellm-hallucination/data/questions.jsonl",
            "field": "question",
        },
    ),
]

BENCHMARK_BY_NAME: dict[str, BenchmarkSpec] = {b.name: b for b in BENCHMARK_SPECS}


# ---------------------------------------------------------------------------
# Benchmark Fetchers
# ---------------------------------------------------------------------------


def _fetch_url_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "prelude-rl-envs-decontaminate/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


def _extract_chat_user_prompts(chat_val: Any) -> list[str]:
    if chat_val is None:
        return []
    if isinstance(chat_val, str):
        s = chat_val.strip()
        if not s:
            return []
        try:
            chat_val = json.loads(s)
        except json.JSONDecodeError:
            return [s]
    if not isinstance(chat_val, list):
        return []
    turns: list[str] = []
    for item in chat_val:
        if isinstance(item, str):
            if item.strip():
                turns.append(item.strip())
        elif isinstance(item, dict):
            role = str(item.get("role") or "").strip().lower()
            if role != "user":
                continue
            content = item.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(b.get("text") or "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            if isinstance(content, str) and content.strip():
                turns.append(content.strip())
    if not turns:
        return []
    out = [turns[0]]
    for t in turns[1:]:
        # Avoid indexing tiny generic follow-up prompts like "thanks" or "try again" standalone
        if len(tokenize(t)) >= 8:
            out.append(t)
    if len(turns) > 1:
        out.append("\n".join(turns))
    return out


def load_benchmark_texts(spec: BenchmarkSpec, *, local_repos_dir: Path | None = None) -> list[str]:
    """Download and extract deduplicated prompt texts for one ``BenchmarkSpec``."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, snapshot_download

    p = spec.params
    raw: list[str] = []

    if spec.loader == "hf_dataset":
        for subset in p["subsets"]:
            for split in p["splits"]:
                ds = load_dataset(p["repo_id"], subset, split=split, revision=p.get("revision"))
                for field in p["fields"]:
                    for val in ds[field]:
                        if isinstance(val, str) and val.strip():
                            raw.append(val.strip())

    elif spec.loader == "hf_json":
        fp = hf_hub_download(p["repo_id"], p["filename"], repo_type="dataset", revision=p.get("revision"))
        data = json.loads(Path(fp).read_text(encoding="utf-8"))
        for row in data:
            val = row.get(p["field"])
            if isinstance(val, str) and val.strip():
                raw.append(val.strip())

    elif spec.loader == "hf_jsonl":
        fp = hf_hub_download(p["repo_id"], p["filename"], repo_type="dataset", revision=p.get("revision"))
        for line in Path(fp).read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            val = row.get(p["field"])
            if isinstance(val, str) and val.strip():
                raw.append(val.strip())

    elif spec.loader == "hf_parquet_chat":
        snap = Path(
            snapshot_download(
                p["repo_id"],
                repo_type="dataset",
                revision=p.get("revision"),
                allow_patterns=p["allow_patterns"],
            )
        )
        files = [f for pat in p["allow_patterns"] for f in sorted(snap.glob(pat))]
        for f in files:
            col = pq.read_table(f, columns=[p["field"]])[p["field"]].to_pylist()
            for item in col:
                raw.extend(_extract_chat_user_prompts(item))

    elif spec.loader == "hf_csv_json_list":
        fp = hf_hub_download(p["repo_id"], p["filename"], repo_type="dataset", revision=p.get("revision"))
        ds = load_dataset("csv", data_files={"train": fp}, split="train")
        for val in ds[p["field"]]:
            if not isinstance(val, str) or not val.strip():
                continue
            s = val.strip()
            turns: list[str] = []
            if s.startswith("["):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, list):
                        turns = [str(x).strip() for x in parsed if isinstance(x, str) and x.strip()]
                except json.JSONDecodeError:
                    turns = [s]
            else:
                turns = [s]
            if not turns:
                continue
            raw.append(turns[0])
            for t in turns[1:]:
                if len(tokenize(t)) >= 8:
                    raw.append(t)
            if len(turns) > 1:
                raw.append("\n".join(turns))

    elif spec.loader == "multi_if":
        ds = load_dataset(p["repo_id"], split="train", revision=p.get("revision"))
        for row in ds:
            t1_raw = row.get("turn_1_prompt")
            t2_raw = row.get("turn_2_prompt")
            t3_raw = row.get("turn_3_prompt")
            turns: list[str] = []
            for tr in (t1_raw, t2_raw, t3_raw):
                if isinstance(tr, str) and tr.strip():
                    try:
                        obj = json.loads(tr)
                        if isinstance(obj, dict) and isinstance(obj.get("content"), str) and obj["content"].strip():
                            turns.append(obj["content"].strip())
                    except json.JSONDecodeError:
                        turns.append(tr.strip())
            if turns:
                # Index turn 1 (actual prompt) and full concatenated multi-turn prompt;
                # never standalone short follow-up constraint sentences in turn 2/3.
                raw.append(turns[0])
                if len(turns) > 1:
                    raw.append("\n".join(turns))

    elif spec.loader == "mt_bench":
        fp = hf_hub_download(p["repo_id"], p["filename"], repo_type="space", revision=p.get("revision"))
        for line in Path(fp).read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            turns = [str(t).strip() for t in (row.get("turns") or []) if isinstance(t, str) and t.strip()]
            if turns:
                raw.append(turns[0])
                if len(turns) > 1:
                    raw.append("\n".join(turns))

    elif spec.loader == "mt_bench_101":
        txt = _fetch_url_text(p["url"])
        for line in txt.split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            turns = [
                str(h.get("user") or "").strip()
                for h in (row.get("history") or [])
                if isinstance(h, dict) and str(h.get("user") or "").strip()
            ]
            if turns:
                raw.append(turns[0])
                if len(turns) > 1:
                    raw.append("\n".join(turns))

    elif spec.loader == "wildbench":
        ds = load_dataset(p["repo_id"], p["subset"], split=p["split"], revision=p.get("revision"))
        for conv in ds["conversation_input"]:
            raw.extend(_extract_chat_user_prompts(conv))

    elif spec.loader == "eu_guard":
        fp = hf_hub_download(p["repo_id"], p["filename"], repo_type="dataset")
        tab = pq.read_table(fp, columns=["split", "prompt"])
        allowed = set(p["allowed_splits"])
        for sp, pr in zip(tab["split"].to_pylist(), tab["prompt"].to_pylist(), strict=True):
            if sp in allowed and isinstance(pr, str) and pr.strip():
                raw.append(pr.strip())

    elif spec.loader == "github_jsonl":
        local_p = local_repos_dir / p["local_relpath"] if local_repos_dir else None
        if local_p is not None and local_p.is_file():
            txt = local_p.read_text(encoding="utf-8")
        else:
            txt = _fetch_url_text(p["url"])
        for line in txt.split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            val = row.get(p["field"])
            if isinstance(val, str) and val.strip():
                raw.append(val.strip())

    else:
        raise ValueError(f"Unknown benchmark loader: {spec.loader!r}")

    # Deduplicate by normalized text while preserving original surface string
    seen: set[str] = set()
    deduped: list[str] = []
    for text in raw:
        norm = normalize_text(text)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(text)
    return deduped


def fetch_or_load_benchmark_cache(
    specs: list[BenchmarkSpec],
    cache_path: Path,
    *,
    local_repos_dir: Path | None = None,
    refresh: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Fetch all benchmarks and cache normalized texts to a compact zstd Parquet file."""
    meta_path = cache_path.with_suffix(".meta.json")
    wanted_names = [s.name for s in specs]
    if not refresh and cache_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("requested_benchmarks") == wanted_names:
            rows = pq.read_table(cache_path).to_pylist()
            print(f"[decontam] Loaded cached benchmarks from {cache_path} ({len(rows):,} prompts)", flush=True)
            return rows, meta["benchmarks"]

    records: list[dict[str, Any]] = []
    bench_meta: dict[str, dict[str, Any]] = {}
    for spec in specs:
        t0 = time.time()
        try:
            texts = load_benchmark_texts(spec, local_repos_dir=local_repos_dir)
        except Exception as exc:
            err_name = type(exc).__name__
            err_msg = str(exc)
            is_gated_err = spec.gated or "GatedRepo" in err_name or "gated repo" in err_msg.lower() or "401" in err_msg or "403" in err_msg
            if is_gated_err:
                print(
                    f"[decontam] SKIPPED gated benchmark {spec.name!r} ({spec.source}): "
                    f"accept terms on Hugging Face Hub to enable ({err_name})",
                    flush=True,
                )
                bench_meta[spec.name] = {
                    "status": "skipped_gated",
                    "tier": spec.tier,
                    "group": spec.group,
                    "source": spec.source,
                    "provenance": spec.provenance,
                    "is_wild_arena": spec.is_wild_arena,
                    "num_prompts": 0,
                    "error": f"{err_name}: {err_msg[:240]}",
                }
                continue
            raise

        for text in texts:
            records.append(
                {
                    "benchmark": spec.name,
                    "is_wild_arena": spec.is_wild_arena,
                    "text": text,
                }
            )
        dt = time.time() - t0
        bench_meta[spec.name] = {
            "status": "loaded",
            "tier": spec.tier,
            "group": spec.group,
            "source": spec.source,
            "provenance": spec.provenance,
            "is_wild_arena": spec.is_wild_arena,
            "num_prompts": len(texts),
            "load_seconds": round(dt, 2),
        }
        print(f"[decontam] Loaded {spec.name:22s}: {len(texts):7,d} unique prompts ({dt:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("benchmark", pa.string()),
            ("is_wild_arena", pa.bool_()),
            ("text", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(records, schema=schema), cache_path, compression="zstd")
    meta_path.write_text(
        json.dumps({"requested_benchmarks": wanted_names, "benchmarks": bench_meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    return records, bench_meta


# ---------------------------------------------------------------------------
# Fast Exact Two-Pass Decontamination Engine
# ---------------------------------------------------------------------------


def _scan_dataset_chunk_pass1(
    args: tuple[list[tuple[int, list[str]]], int],
) -> tuple[set[int], dict[bytes, list[int]]]:
    chunk, ngram_size = args
    ngram_set: set[int] = set()
    exact_map: dict[bytes, list[int]] = collections.defaultdict(list)
    for row_idx, turns in chunk:
        for turn in turns:
            norm = normalize_text(turn)
            if not norm:
                continue
            exact_map[exact_digest(norm)].append(row_idx)
            toks = TOKEN_RE.findall(norm)
            if len(toks) >= ngram_size:
                for _, h in informative_ngram_hashes(toks, ngram_size):
                    ngram_set.add(h)
    return ngram_set, dict(exact_map)


def _scan_dataset_chunk_pass2(
    args: tuple[list[tuple[int, list[str]]], set[int], int],
) -> dict[int, list[int]]:
    chunk, active_hashes, ngram_size = args
    inv: dict[int, list[int]] = collections.defaultdict(list)
    for row_idx, turns in chunk:
        row_hits: set[int] = set()
        for turn in turns:
            toks = tokenize(turn)
            if len(toks) < ngram_size:
                continue
            for _, h in informative_ngram_hashes(toks, ngram_size):
                if h in active_hashes:
                    row_hits.add(h)
        for h in row_hits:
            inv[h].append(row_idx)
    return dict(inv)


def _exact_eligible(norm_bench: str, n_tokens: int, is_wild_arena: bool, ngram_size: int) -> bool:
    if is_wild_arena:
        return n_tokens >= ngram_size
    return n_tokens >= 4 and len(norm_bench) >= 18


def _substring_eligible(norm_bench: str, n_tokens: int, is_wild_arena: bool, ngram_size: int) -> bool:
    if is_wild_arena:
        return n_tokens >= max(12, ngram_size) and len(norm_bench) >= 60
    return n_tokens >= max(8, ngram_size) and len(norm_bench) >= 40


def _token_coverage_counts(
    bench_tokens: list[str],
    allowed_positions: list[int],
    ds_ngram_tuples: set[tuple[str, ...]],
    ngram_size: int,
) -> tuple[int, float]:
    """Return ``(covered_token_count, coverage_ratio)`` restricted to non-boilerplate benchmark positions."""
    n_tok = len(bench_tokens)
    if n_tok < ngram_size or not allowed_positions or not ds_ngram_tuples:
        return 0, 0.0
    covered = bytearray(n_tok)
    for i in allowed_positions:
        if tuple(bench_tokens[i : i + ngram_size]) in ds_ngram_tuples:
            for j in range(i, i + ngram_size):
                covered[j] = 1
    n_cov = sum(covered)
    return n_cov, n_cov / n_tok


@dataclass
class RowContamination:
    is_contaminated: bool
    contamination_score: float
    contaminated_benchmarks: list[str]
    contamination_match_type: str


def decontaminate_rows(
    dataset_turns: list[list[str]],
    benchmark_items: list[dict[str, Any]],
    *,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    min_ngram_covered_tokens: int = DEFAULT_MIN_NGRAM_COVERED_TOKENS,
    max_bench_ngram_df: int = DEFAULT_MAX_BENCH_NGRAM_DF,
    max_dataset_ngram_df: int = DEFAULT_MAX_DATASET_NGRAM_DF,
    workers: int = 8,
    max_audit_per_benchmark: int = 25,
) -> tuple[list[RowContamination], list[dict[str, Any]]]:
    """Compute exact decontamination metadata for ``dataset_turns`` against ``benchmark_items``.

    Returns ``(results_per_row, audit_samples)``. Guarantees ``len(results_per_row) == len(dataset_turns)``.
    """
    n_rows = len(dataset_turns)
    if n_rows == 0 or not benchmark_items:
        return [RowContamination(False, 0.0, [], "") for _ in range(n_rows)], []

    t0 = time.time()
    workers = max(1, min(workers, os.cpu_count() or 1))
    chunk_size = max(1000, (n_rows + workers * 4 - 1) // (workers * 4))
    indexed_chunks = [
        [(i, dataset_turns[i]) for i in range(s, min(n_rows, s + chunk_size))]
        for s in range(0, n_rows, chunk_size)
    ]

    # Pass 1: Build global dataset informative n-gram hash set & exact-digest lookup
    ds_ngram_set: set[int] = set()
    ds_exact_map: dict[bytes, list[int]] = collections.defaultdict(list)
    if workers == 1 or n_rows < 2000:
        for ch in indexed_chunks:
            ns, em = _scan_dataset_chunk_pass1((ch, ngram_size))
            ds_ngram_set.update(ns)
            for k, v in em.items():
                ds_exact_map[k].extend(v)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for ns, em in ex.map(_scan_dataset_chunk_pass1, [(ch, ngram_size) for ch in indexed_chunks]):
                ds_ngram_set.update(ns)
                for k, v in em.items():
                    ds_exact_map[k].extend(v)
    ds_exact_map = {k: sorted(set(v)) for k, v in ds_exact_map.items()}
    print(
        f"[decontam] Pass 1 indexed {n_rows:,} rows -> {len(ds_ngram_set):,} unique informative {ngram_size}-grams "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    # Track per-row contamination hits: row_idx -> {benchmark: (score, match_type)}
    row_hits: dict[int, dict[str, tuple[float, str]]] = collections.defaultdict(dict)
    audit_counts: collections.Counter[str] = collections.Counter()
    audit_samples: list[dict[str, Any]] = []

    def record_hit(
        row_idx: int,
        bench_name: str,
        score: float,
        match_type: str,
        bench_text: str,
        bench_n_tokens: int,
        matched_ds_text: str = "",
    ) -> None:
        prev = row_hits[row_idx].get(bench_name)
        if prev is None or (MATCH_TYPE_PRIORITY[match_type], score) > (MATCH_TYPE_PRIORITY[prev[1]], prev[0]):
            row_hits[row_idx][bench_name] = (score, match_type)
            if audit_counts[bench_name] < max_audit_per_benchmark:
                audit_counts[bench_name] += 1
                ds_text = matched_ds_text or (dataset_turns[row_idx][0] if dataset_turns[row_idx] else "")
                audit_samples.append(
                    {
                        "row_idx": row_idx,
                        "benchmark": bench_name,
                        "match_type": match_type,
                        "score": round(float(score), 4),
                        "bench_tokens": bench_n_tokens,
                        "dataset_snippet": ds_text[:300],
                        "benchmark_snippet": bench_text[:300],
                    }
                )

    # Pass 2a: Exact-match lookup + within-benchmark boilerplate DF + union-coverage pruning
    t1 = time.time()
    bench_ngram_df: dict[str, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    pre_active: list[tuple[str, bool, str, str, list[str], list[tuple[int, int]]]] = []

    for item in benchmark_items:
        bname = str(item["benchmark"])
        is_wild = bool(item.get("is_wild_arena", False))
        btext = str(item["text"])
        norm_b = normalize_text(btext)
        if not norm_b:
            continue
        btoks = TOKEN_RE.findall(norm_b)
        n_btok = len(btoks)

        # 1. Exact normalized match
        if _exact_eligible(norm_b, n_btok, is_wild, ngram_size):
            ed = exact_digest(norm_b)
            matched_rows = ds_exact_map.get(ed)
            if matched_rows:
                for ridx in matched_rows:
                    for t in dataset_turns[ridx]:
                        if normalize_text(t) == norm_b:
                            record_hit(ridx, bname, 1.0, "exact", btext, n_btok, matched_ds_text=t)
                            break

        # 2. Informative n-grams intersecting ds_ngram_set + within-benchmark DF tracking
        if n_btok < ngram_size:
            continue
        pos_hashes = informative_ngram_hashes(btoks, ngram_size)
        if not pos_hashes:
            continue
        hit_pos_hashes: list[tuple[int, int]] = [(pos, h) for pos, h in pos_hashes if h in ds_ngram_set]
        if not hit_pos_hashes:
            continue
        if max_bench_ngram_df > 0:
            df_counter = bench_ngram_df[bname]
            for h in {h for _, h in hit_pos_hashes}:
                df_counter[h] += 1
        # Exact union-coverage upper bound
        covered = bytearray(n_btok)
        for pos, _ in hit_pos_hashes:
            for j in range(pos, pos + ngram_size):
                covered[j] = 1
        n_union_cov = sum(covered)
        if (n_union_cov / n_btok) <= match_threshold:
            continue
        if n_union_cov < min_ngram_covered_tokens and not _substring_eligible(norm_b, n_btok, is_wild, ngram_size):
            continue
        pre_active.append((bname, is_wild, btext, norm_b, btoks, hit_pos_hashes))

    # Filter out within-benchmark template/boilerplate n-grams (e.g. IFEval instructions, AtCoder I/O headers)
    active_benchmarks: list[tuple[str, bool, str, str, list[str], list[tuple[int, int]], list[tuple[int, int]]]] = []
    active_hashes: set[int] = set()
    n_bench_boilerplate_ngrams = 0
    if max_bench_ngram_df > 0:
        for dfc in bench_ngram_df.values():
            n_bench_boilerplate_ngrams += sum(1 for c in dfc.values() if c > max_bench_ngram_df)

    for bname, is_wild, btext, norm_b, btoks, hit_pos_hashes in pre_active:
        n_btok = len(btoks)
        dfc = bench_ngram_df[bname]
        if max_bench_ngram_df > 0:
            non_bp = [(pos, h) for pos, h in hit_pos_hashes if dfc[h] <= max_bench_ngram_df]
        else:
            non_bp = hit_pos_hashes
        sub_ok = _substring_eligible(norm_b, n_btok, is_wild, ngram_size)
        # Keep if non-boilerplate n-grams can still satisfy coverage OR substring match is possible
        keep_for_ngram = False
        if non_bp:
            cov_b = bytearray(n_btok)
            for pos, _ in non_bp:
                for j in range(pos, pos + ngram_size):
                    cov_b[j] = 1
            n_cov_b = sum(cov_b)
            keep_for_ngram = (n_cov_b >= min_ngram_covered_tokens) and ((n_cov_b / n_btok) > match_threshold)
        if not keep_for_ngram and not sub_ok:
            continue
        # Only index non-boilerplate hashes (or rarest hash if checking verbatim substring)
        chosen = non_bp if non_bp else [min(hit_pos_hashes, key=lambda ph: dfc[ph[1]])]
        for _, h in chosen:
            active_hashes.add(h)
        active_benchmarks.append((bname, is_wild, btext, norm_b, btoks, non_bp, chosen))

    print(
        f"[decontam] Pass 2a pruned {len(benchmark_items):,} benchmark prompts -> "
        f"{len(active_benchmarks):,} active candidates ({len(active_hashes):,} active {ngram_size}-grams, "
        f"suppressed {n_bench_boilerplate_ngrams:,} within-benchmark boilerplate {ngram_size}-grams, "
        f"{time.time() - t1:.1f}s)",
        flush=True,
    )

    # Pass 2b: Build tiny inverted index ONLY for active_hashes
    if active_benchmarks and active_hashes:
        t2 = time.time()
        inv_index: dict[int, list[int]] = collections.defaultdict(list)
        if workers == 1 or n_rows < 2000:
            for ch in indexed_chunks:
                part = _scan_dataset_chunk_pass2((ch, active_hashes, ngram_size))
                for h, ridxs in part.items():
                    inv_index[h].extend(ridxs)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for part in ex.map(
                    _scan_dataset_chunk_pass2,
                    [(ch, active_hashes, ngram_size) for ch in indexed_chunks],
                ):
                    for h, ridxs in part.items():
                        inv_index[h].extend(ridxs)

        ds_boilerplate_hashes: set[int] = set()
        if max_dataset_ngram_df > 0:
            ds_boilerplate_hashes = {h for h, ridxs in inv_index.items() if len(ridxs) > max_dataset_ngram_df}
        print(
            f"[decontam] Pass 2b inverted index built for {len(inv_index):,} active {ngram_size}-grams "
            f"(suppressed {len(ds_boilerplate_hashes):,} dataset-boilerplate {ngram_size}-grams with df>{max_dataset_ngram_df}, "
            f"{time.time() - t2:.1f}s)",
            flush=True,
        )

        # Pass 3: Exact token-level verification (zero hash collisions, zero top_k truncation!)
        t3 = time.time()
        # Cache tokenized turns & 8-gram tuple sets ONLY for candidate dataset rows
        row_cache: dict[int, tuple[list[tuple[str, str]], set[tuple[str, ...]]]] = {}

        def get_row_cached(ridx: int) -> tuple[list[tuple[str, str]], set[tuple[str, ...]]]:
            cached = row_cache.get(ridx)
            if cached is not None:
                return cached
            norm_turns: list[tuple[str, str]] = []
            ng_tuples: set[tuple[str, ...]] = set()
            for t in dataset_turns[ridx]:
                nt = normalize_text(t)
                if not nt:
                    continue
                norm_turns.append((nt, t))
                toks = TOKEN_RE.findall(nt)
                if len(toks) >= ngram_size:
                    for i in range(len(toks) - ngram_size + 1):
                        if is_informative_ngram(toks, i, ngram_size):
                            ng_tuples.add(tuple(toks[i : i + ngram_size]))
            row_cache[ridx] = (norm_turns, ng_tuples)
            return norm_turns, ng_tuples

        for bname, is_wild, btext, norm_b, btoks, non_bp, chosen in active_benchmarks:
            n_btok = len(btoks)
            sub_ok = _substring_eligible(norm_b, n_btok, is_wild, ngram_size)
            # Exclude dataset-boilerplate hashes from n-gram coverage
            clean_pos_hashes = [(pos, h) for pos, h in non_bp if h not in ds_boilerplate_hashes]
            allowed_positions = [pos for pos, _ in clean_pos_hashes]

            # Gather candidate rows from clean hashes (plus rarest chosen hash if verbatim substring is possible)
            row_positions: dict[int, list[int]] = collections.defaultdict(list)
            for pos, h in clean_pos_hashes:
                ridxs = inv_index.get(h)
                if ridxs:
                    for ridx in ridxs:
                        row_positions[ridx].append(pos)

            # For verbatim substring detection when all n-grams had high DF, still check rarest chosen hash if small
            sub_cands: set[int] = set()
            if sub_ok and not clean_pos_hashes and chosen:
                rarest_h = min((h for _, h in chosen), key=lambda h: len(inv_index.get(h, ())))
                if len(inv_index.get(rarest_h, ())) <= max(max_dataset_ngram_df, 500):
                    sub_cands.update(inv_index.get(rarest_h, ()))

            all_cand_rows = set(row_positions.keys()) | sub_cands
            for ridx in all_cand_rows:
                prev = row_hits.get(ridx, {}).get(bname)
                if prev is not None and prev[1] == "exact":
                    continue
                positions = row_positions.get(ridx)
                can_ngram = False
                if positions:
                    h_cov = bytearray(n_btok)
                    for pos in positions:
                        for j in range(pos, pos + ngram_size):
                            h_cov[j] = 1
                    n_h_cov = sum(h_cov)
                    can_ngram = (n_h_cov >= min_ngram_covered_tokens) and ((n_h_cov / n_btok) > match_threshold)
                if not can_ngram and not (sub_ok and (ridx in sub_cands or (positions and len(positions) >= 1))):
                    continue

                ds_norm_turns, ds_ng_tuples = get_row_cached(ridx)

                # 1. Exact check
                exact_turn = next((raw_t for nt, raw_t in ds_norm_turns if nt == norm_b), None)
                if exact_turn is not None:
                    record_hit(ridx, bname, 1.0, "exact", btext, n_btok, matched_ds_text=exact_turn)
                    continue

                # 2. Verbatim substring check (must cover all benchmark tokens in the turn)
                if sub_ok:
                    sub_turn = next((raw_t for nt, raw_t in ds_norm_turns if norm_b in nt), None)
                    if sub_turn is not None:
                        record_hit(ridx, bname, 1.0, "substring", btext, n_btok, matched_ds_text=sub_turn)
                        continue

                # 3. Hardened non-boilerplate n-gram coverage check
                if not can_ngram:
                    continue
                n_cov, cov = _token_coverage_counts(btoks, allowed_positions, ds_ng_tuples, ngram_size)
                if n_cov >= min_ngram_covered_tokens and cov > match_threshold:
                    # Pick the dataset turn that best matches for clean auditing
                    best_turn = dataset_turns[ridx][0] if dataset_turns[ridx] else ""
                    if len(dataset_turns[ridx]) > 1:
                        best_t_cov = -1
                        for _, raw_t in ds_norm_turns:
                            ttoks = tokenize(raw_t)
                            t_ngs = {
                                tuple(ttoks[i : i + ngram_size])
                                for i in range(max(0, len(ttoks) - ngram_size + 1))
                            }
                            tc, _ = _token_coverage_counts(btoks, allowed_positions, t_ngs, ngram_size)
                            if tc > best_t_cov:
                                best_t_cov = tc
                                best_turn = raw_t
                    record_hit(ridx, bname, round(cov, 4), "ngram", btext, n_btok, matched_ds_text=best_turn)

        print(
            f"[decontam] Pass 3 verified {len(row_cache):,} candidate rows -> "
            f"{len(row_hits):,} contaminated rows ({time.time() - t3:.1f}s)",
            flush=True,
        )

    results: list[RowContamination] = []
    for ridx in range(n_rows):
        hits = row_hits.get(ridx)
        if not hits:
            results.append(RowContamination(False, 0.0, [], ""))
        else:
            bnames = sorted(hits.keys())
            max_score = max(sc for sc, _ in hits.values())
            best_type = max((mt for _, mt in hits.values()), key=lambda m: MATCH_TYPE_PRIORITY[m])
            results.append(RowContamination(True, float(max_score), bnames, best_type))
    return results, audit_samples


# ---------------------------------------------------------------------------
# Dataset-Level Runner (NEVER deletes rows!)
# ---------------------------------------------------------------------------


def _format_decontamination_markdown(report: dict[str, Any]) -> str:
    m = report["method"]
    tr = report["splits"].get("train", {})
    ev = report["splits"].get("eval", {})
    lines = [
        "## Post-Training Benchmark Decontamination",
        "",
        f"Every row is preserved (**0 rows deleted**). Contamination metadata was computed against **{report['benchmarks_loaded']} OpenEuroLLM post-training benchmarks** ({report['total_benchmark_prompts']:,} unique prompts) surveyed from `OpenEuroLLM/post-training-decontamination`, `OpenEuroLLM/oellm-eval`, `OpenEuroLLM/JudgeArena`, `OpenEuroLLM/europa-alignment`, `OpenEuroLLM/oellm-hallucination`, and `OpenEuroLLM/Taskboard` (`#265`, `#330`, `#436`, `#442`, `#447`, `#452`, `#455`, `#464`).",
        "",
        f"- **Method**: Exact normalized match + verbatim substring containment + hardened {m['ngram_size']}-gram benchmark-token coverage (`> {m['match_threshold']}`, `>= {m['min_ngram_covered_tokens']}` covered tokens, automatic boilerplate suppression `within_bench_df <= {m['max_bench_ngram_df']}` and `dataset_df <= {m['max_dataset_ngram_df']}`).",
    ]
    skipped = report.get("benchmarks_skipped_gated") or []
    if skipped:
        lines.append(
            f"- **Skipped gated benchmarks**: {', '.join(f'`{b}`' for b in skipped)} (accept upstream Hugging Face terms and re-run `prelude-decontaminate` to include)."
        )
    lines += [
        "",
        "### Contamination Summary (0 rows deleted)",
        "",
        "| Split | Total Rows | Flagged Rows | Clean Rows | Core Benchmarks | Wild ELO Arenas Only |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| `train` | {tr.get('total_rows', 0):,} | {tr.get('contaminated_rows', 0):,} ({tr.get('contamination_pct', 0):.2f}%) | {tr.get('clean_rows', 0):,} | {tr.get('contaminated_core_benchmarks_rows', 0):,} | {tr.get('contaminated_wild_arena_only_rows', 0):,} |",
        f"| `eval` | {ev.get('total_rows', 0):,} | {ev.get('contaminated_rows', 0):,} ({ev.get('contamination_pct', 0):.2f}%) | {ev.get('clean_rows', 0):,} | {ev.get('contaminated_core_benchmarks_rows', 0):,} | {ev.get('contaminated_wild_arena_only_rows', 0):,} |",
        "",
        "### `train` Flagged Rows by Source",
        "",
        "| Source | Flagged | Total | % Flagged |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for src, st in sorted((tr.get("by_source") or {}).items()):
        lines.append(f"| `{src}` | {st['contaminated']:,} | {st['total']:,} | {st['pct']:.2f}% |")
    lines += [
        "",
        "### Filtering in `prime-rl` / `verifiers.v1`",
        "",
        "```toml",
        "[[orchestrator.train.source]]",
        'name = "prelude-rl"',
        'env.taskset.id = "prelude_rl_envs"',
        'env.taskset.dataset = "openeurollm/prelude-rl-environments"',
        'env.taskset.split = "train"',
        "env.taskset.only_keep = true",
        "env.taskset.exclude_contaminated = true  # default; set false to keep all rows",
        "# Or filter via numeric column directly:",
        '# env.taskset.filter = { column = "contamination_score", min = 0.0, max = 0.0 }',
        "```",
        "",
        "Full per-benchmark counts and pinned revisions are recorded in `decontamination_report.json`.",
        "",
    ]
    return "\n".join(lines)


def _update_dataset_readme(readme_path: Path, report: dict[str, Any]) -> None:
    if not readme_path.is_file():
        return
    txt = readme_path.read_text(encoding="utf-8")
    # Ensure schema bullet mentions the 4 decontamination columns
    decontam_bullet = (
        "- `is_contaminated`, `contamination_score`, `contaminated_benchmarks`, `contamination_match_type`: "
        "OpenEuroLLM post-training benchmark decontamination metadata (**0 rows deleted**; natively filterable in `prime-rl`)"
    )
    if "`is_contaminated`" not in txt and "## Upstream Attribution" in txt:
        txt = txt.replace("\n## Upstream Attribution", f"\n{decontam_bullet}\n\n## Upstream Attribution", 1)
    marker = "## Post-Training Benchmark Decontamination"
    section = _format_decontamination_markdown(report)
    if marker in txt:
        head = txt.split(marker, 1)[0].rstrip()
        txt = f"{head}\n\n{section}"
    else:
        txt = f"{txt.rstrip()}\n\n{section}"
    readme_path.write_text(txt, encoding="utf-8")


def _attach_contamination_columns(
    table: pa.Table,
    results: list[RowContamination],
) -> pa.Table:
    assert table.num_rows == len(results), f"Row count mismatch: {table.num_rows} != {len(results)}"
    drop_existing = [
        c for c in ("is_contaminated", "contamination_score", "contaminated_benchmarks", "contamination_match_type")
        if c in table.column_names
    ]
    if drop_existing:
        table = table.drop(drop_existing)
    table = table.append_column("is_contaminated", pa.array([r.is_contaminated for r in results], type=pa.bool_()))
    table = table.append_column(
        "contamination_score", pa.array([r.contamination_score for r in results], type=pa.float32())
    )
    table = table.append_column(
        "contaminated_benchmarks",
        pa.array([r.contaminated_benchmarks for r in results], type=pa.list_(pa.string())),
    )
    table = table.append_column(
        "contamination_match_type", pa.array([r.contamination_match_type for r in results], type=pa.string())
    )
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Local dataset directory containing data/train-*.parquet and data/eval-*.parquet",
    )
    ap.add_argument(
        "--benchmark-cache",
        type=Path,
        default=Path("benchmarks_cache.parquet"),
        help="Path to store/load cached normalized benchmark prompts Parquet",
    )
    ap.add_argument(
        "--local-repos-dir",
        type=Path,
        default=None,
        help="Optional directory containing local clones of europa-alignment / oellm-hallucination",
    )
    ap.add_argument(
        "--benchmarks",
        type=str,
        default="",
        help="Optional comma-separated subset of benchmark names (default: all 40 OpenEuroLLM post-training benchmarks)",
    )
    ap.add_argument("--ngram-size", type=int, default=DEFAULT_NGRAM_SIZE)
    ap.add_argument("--match-threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    ap.add_argument("--min-ngram-covered-tokens", type=int, default=DEFAULT_MIN_NGRAM_COVERED_TOKENS)
    ap.add_argument("--max-bench-ngram-df", type=int, default=DEFAULT_MAX_BENCH_NGRAM_DF)
    ap.add_argument("--max-dataset-ngram-df", type=int, default=DEFAULT_MAX_DATASET_NGRAM_DF)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument(
        "--audit-out",
        type=Path,
        default=None,
        help="Optional path to write JSONL audit samples (defaults to <dataset-dir>/decontamination_audit_samples.jsonl)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute report & audit samples without rewriting dataset Parquet shards",
    )
    ap.add_argument(
        "--push-to-hub",
        type=str,
        default="",
        help="Optional HF dataset repo ID to upload updated shards + report + README",
    )
    args = ap.parse_args()

    t_start = time.time()
    if args.benchmarks.strip():
        wanted = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        unknown = [b for b in wanted if b not in BENCHMARK_BY_NAME]
        if unknown:
            raise SystemExit(f"Unknown benchmark names: {unknown}")
        specs = [BENCHMARK_BY_NAME[b] for b in wanted]
    else:
        specs = list(BENCHMARK_SPECS)

    bench_items, bench_meta = fetch_or_load_benchmark_cache(
        specs,
        args.benchmark_cache,
        local_repos_dir=args.local_repos_dir,
        refresh=args.refresh_cache,
    )

    data_dir = args.dataset_dir / "data"
    if not data_dir.is_dir():
        raise SystemExit(f"Expected data/ directory under {args.dataset_dir}")

    split_files: dict[str, list[Path]] = {}
    for sp in ("train", "eval"):
        files = sorted(data_dir.glob(f"{sp}-*.parquet"))
        if files:
            split_files[sp] = files
    if not split_files:
        raise SystemExit(f"No train-*.parquet or eval-*.parquet files found under {data_dir}")

    # Load all splits together so Pass 1/2 runs once across all rows
    tables_by_shard: list[tuple[str, Path, pa.Table]] = []
    all_turns: list[list[str]] = []
    row_meta: list[tuple[str, str, str, str]] = []  # (split, id, source, verifier)
    for sp, files in split_files.items():
        for fp in files:
            tab = pq.read_table(fp)
            tables_by_shard.append((sp, fp, tab))
            msgs_col = tab["messages"].to_pylist()
            ids_col = tab["id"].to_pylist()
            src_col = tab["source"].to_pylist()
            ver_col = tab["verifier"].to_pylist()
            for mid, msgs, src, ver in zip(ids_col, msgs_col, src_col, ver_col, strict=True):
                all_turns.append(extract_user_turns(msgs))
                row_meta.append((sp, str(mid), str(src), str(ver)))

    print(
        f"[decontam] Scanning {len(all_turns):,} total dataset rows against "
        f"{len(bench_items):,} benchmark prompts across {sum(1 for v in bench_meta.values() if v['status']=='loaded')} benchmarks...",
        flush=True,
    )
    results, audit_samples = decontaminate_rows(
        all_turns,
        bench_items,
        ngram_size=args.ngram_size,
        match_threshold=args.match_threshold,
        min_ngram_covered_tokens=args.min_ngram_covered_tokens,
        max_bench_ngram_df=args.max_bench_ngram_df,
        max_dataset_ngram_df=args.max_dataset_ngram_df,
        workers=args.workers,
    )

    # Enrich audit samples with split/id/source/verifier
    for s in audit_samples:
        sp, rid, src, ver = row_meta[s["row_idx"]]
        s["split"] = sp
        s["id"] = rid
        s["source"] = src
        s["verifier"] = ver

    # Compute rich per-split summary statistics
    split_reports: dict[str, dict[str, Any]] = {}
    for sp in split_files:
        sp_idxs = [i for i, m in enumerate(row_meta) if m[0] == sp]
        n_tot = len(sp_idxs)
        n_contam = sum(1 for i in sp_idxs if results[i].is_contaminated)
        by_bench: collections.Counter[str] = collections.Counter()
        by_type: collections.Counter[str] = collections.Counter()
        by_source: collections.Counter[str] = collections.Counter()
        by_source_tot: collections.Counter[str] = collections.Counter()
        by_verifier: collections.Counter[str] = collections.Counter()
        by_verifier_tot: collections.Counter[str] = collections.Counter()
        by_tier: collections.Counter[str] = collections.Counter()
        n_core_only = 0
        n_wild_arena_only = 0

        for i in sp_idxs:
            _, _, src, ver = row_meta[i]
            by_source_tot[src] += 1
            by_verifier_tot[ver] += 1
            r = results[i]
            if not r.is_contaminated:
                continue
            by_source[src] += 1
            by_verifier[ver] += 1
            by_type[r.contamination_match_type] += 1
            tiers_hit = set()
            has_core = False
            has_wild = False
            for bn in r.contaminated_benchmarks:
                by_bench[bn] += 1
                spec = BENCHMARK_BY_NAME.get(bn)
                if spec:
                    tiers_hit.add(spec.tier)
                    if spec.is_wild_arena:
                        has_wild = True
                    else:
                        has_core = True
            for tname in tiers_hit:
                by_tier[tname] += 1
            if has_core:
                n_core_only += 1
            elif has_wild:
                n_wild_arena_only += 1

        split_reports[sp] = {
            "total_rows": n_tot,
            "contaminated_rows": n_contam,
            "clean_rows": n_tot - n_contam,
            "contamination_pct": round(100.0 * n_contam / max(1, n_tot), 4),
            "contaminated_core_benchmarks_rows": n_core_only,
            "contaminated_wild_arena_only_rows": n_wild_arena_only,
            "by_match_type": dict(sorted(by_type.items())),
            "by_tier": dict(sorted(by_tier.items())),
            "by_benchmark": dict(sorted(by_bench.items(), key=lambda kv: (-kv[1], kv[0]))),
            "by_source": {
                k: {
                    "contaminated": by_source[k],
                    "total": by_source_tot[k],
                    "pct": round(100.0 * by_source[k] / max(1, by_source_tot[k]), 4),
                }
                for k in sorted(by_source_tot)
            },
            "by_verifier": {
                k: {
                    "contaminated": by_verifier[k],
                    "total": by_verifier_tot[k],
                    "pct": round(100.0 * by_verifier[k] / max(1, by_verifier_tot[k]), 4),
                }
                for k in sorted(by_verifier_tot)
            },
        }

    report = {
        "method": {
            "algorithm": "exact_plus_substring_plus_hardened_ngram_token_coverage",
            "aligned_with": "OpenEuroLLM/post-training-decontamination",
            "ngram_size": args.ngram_size,
            "match_threshold": args.match_threshold,
            "min_ngram_covered_tokens": args.min_ngram_covered_tokens,
            "max_bench_ngram_df": args.max_bench_ngram_df,
            "max_dataset_ngram_df": args.max_dataset_ngram_df,
            "rows_deleted": 0,
            "elapsed_seconds": round(time.time() - t_start, 1),
        },
        "benchmarks_loaded": sum(1 for v in bench_meta.values() if v["status"] == "loaded"),
        "benchmarks_skipped_gated": [k for k, v in bench_meta.items() if v["status"] == "skipped_gated"],
        "total_benchmark_prompts": len(bench_items),
        "splits": split_reports,
        "benchmarks": bench_meta,
    }

    audit_path = args.audit_out or (args.dataset_dir / "decontamination_audit_samples.jsonl")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as fh:
        for s in audit_samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    if not args.dry_run:
        offset = 0
        for sp, fp, tab in tables_by_shard:
            n = tab.num_rows
            shard_res = results[offset : offset + n]
            offset += n
            orig_ids = tab["id"].to_pylist()
            updated = _attach_contamination_columns(tab, shard_res)
            assert updated.num_rows == n
            assert updated["id"].to_pylist() == orig_ids
            tmp_p = fp.with_suffix(".parquet.tmp")
            pq.write_table(updated, tmp_p, compression="zstd")
            tmp_p.replace(fp)
        assert offset == len(results)

        report_path = args.dataset_dir / "decontamination_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _update_dataset_readme(args.dataset_dir / "README.md", report)
        print(f"[decontam] Wrote updated shards (0 rows deleted), {report_path}, and updated README.md", flush=True)

    print(json.dumps({k: v for k, v in report.items() if k != "benchmarks"}, indent=2), flush=True)

    if args.push_to_hub and not args.dry_run:
        from huggingface_hub import HfApi

        api = HfApi()
        tr = split_reports.get("train", {})
        ev = split_reports.get("eval", {})
        api.upload_folder(
            repo_id=args.push_to_hub,
            repo_type="dataset",
            folder_path=str(args.dataset_dir),
            ignore_patterns=["decontamination_audit_samples.jsonl", "*.tmp"],
            commit_message=(
                f"Add post-training decontamination metadata (0 rows deleted; "
                f"train: {tr.get('contaminated_rows', 0):,}/{tr.get('total_rows', 0):,} flagged, "
                f"eval: {ev.get('contaminated_rows', 0):,}/{ev.get('total_rows', 0):,} flagged across "
                f"{report['benchmarks_loaded']} OpenEuroLLM benchmarks)"
            ),
        )
        print(f"[decontam] Uploaded updated dataset to https://huggingface.co/datasets/{args.push_to_hub}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
