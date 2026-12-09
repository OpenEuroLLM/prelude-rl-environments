"""Standalone verifiable RL graders (Math, 54-constraint IFEvalG, Python code, and code_stdio).

Extracted cleanly from oellm-rlvr with zero cluster/TMAX/Ray dependencies so it works identically
inside ``verifiers.v1`` / ``prime-rl`` and standalone validation workers on any cluster.
"""
from __future__ import annotations

import ast
import asyncio
import builtins
import json
import math
import os
import re
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _rm_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def ensure_nltk_punkt() -> None:
    """Ensure NLTK ``punkt_tab`` / ``punkt`` tokenizers are available (HPC-safe private dir fallback)."""
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
        return
    except LookupError:
        pass
    dl_dir = Path(os.environ.get("NLTK_DATA") or f"/tmp/nltk_data_{os.getuid()}")
    dl_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(dl_dir, 0o700)
    except OSError:
        pass
    if str(dl_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(dl_dir))
    nltk.download("punkt_tab", download_dir=str(dl_dir), quiet=True)
    nltk.download("punkt", download_dir=str(dl_dir), quiet=True)


def get_ifeval_registry() -> dict[str, Any]:
    """Load and return the vendored 54-constraint IFEvalG ``INSTRUCTION_DICT``."""
    from prelude_rl_envs.IFEvalG import instructions_registry

    return instructions_registry.INSTRUCTION_DICT


_IFEVAL_LIST_KWARGS: frozenset[str] = frozenset({"keywords", "forbidden_words", "phrases", "words"})


def parse_verifier_weights(raw: str | None = None) -> dict[str, float]:
    """Parse ``OELLM_VERIFIER_WEIGHTS`` from JSON (``{"ifeval_direct": 2.0}``) or ``k=v,k2=v2``."""
    spec = os.environ.get("OELLM_VERIFIER_WEIGHTS", "") if raw is None else raw
    spec = spec.strip()
    if not spec:
        return {}
    if spec.startswith("{"):
        parsed = json.loads(spec)
        if not isinstance(parsed, dict):
            raise ValueError(f"OELLM_VERIFIER_WEIGHTS JSON must be an object, got {type(parsed).__name__}")
        return {str(k).strip().lower(): float(v) for k, v in parsed.items()}
    out: dict[str, float] = {}
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid OELLM_VERIFIER_WEIGHTS entry {item!r}; expected name=weight")
        k, v = item.split("=", 1)
        out[k.strip().lower()] = float(v.strip())
    return out


def normalize_ifeval_kwargs(instruction_id: str, kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize IFEvalG constraint kwargs cleanly.

    Drops ``None`` values and unwraps 1-element lists for scalar fields (e.g., Nemotron /
    IF_multi_constraints_upto5 wrap ``keyword1=['team']`` on ``count:count_increment_word``,
    which otherwise raises ``AttributeError: 'list' object has no attribute 'strip'``).
    """
    if not kwargs:
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in kwargs.items():
        if v is None:
            continue
        if k not in _IFEVAL_LIST_KWARGS and isinstance(v, list) and len(v) == 1:
            v = v[0]
        cleaned[k] = v
    return cleaned


_IFEVAL_NON_LATIN_LANGS: frozenset[str] = frozenset({
    "ar", "bg", "bn", "fa", "gu", "he", "hi", "ja", "kn", "ko",
    "ml", "mr", "ne", "pa", "ru", "ta", "te", "th", "uk", "ur", "zh",
})

_IFEVAL_ASCII_WORD_OR_LETTER_CONSTRAINTS: frozenset[str] = frozenset({
    "first_word:first_word_sent",
    "first_word:first_word_answer",
    "last_word:last_word_sent",
    "last_word:last_word_answer",
    "keywords:word_once",
    "keywords:existence",
    "keywords:frequency",
    "keywords:word_count_different_numbers",
    "keywords:keyword_specific_position",
    "count:count_increment_word",
    "copy:repeat_phrase",
    "keywords:letter_frequency",
    "letters:letter_counting2",
})

_IFEVAL_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_LANGDETECT_LOCK = threading.Lock()


def is_impossible_ifeval_constraint(instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Detect syntactically valid but logically impossible single IFEvalG constraints."""
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        np_val = kwargs.get("num_paragraphs")
        nth_val = kwargs.get("nth_paragraph")
        if isinstance(np_val, (int, float)) and isinstance(nth_val, (int, float)) and nth_val > np_val:
            return True
    if instruction_id == "new:copy_span_idx":
        p2r = kwargs.get("prompt_to_repeat")
        ns = kwargs.get("n_start")
        ne = kwargs.get("n_end")
        if isinstance(p2r, str) and isinstance(ns, int) and isinstance(ne, int):
            if ns < 0 or ne <= ns or ns >= len(p2r):
                return True
    return False


_IMPOSSIBLE_NTH_PARA_PROMPT_RE = re.compile(
    r"There should be (\d+) paragraphs?\..*?Paragraph (\d+) must start with",
    re.IGNORECASE | re.DOTALL,
)


def has_impossible_ifeval_prompt_text(prompt_text: str | None) -> bool:
    """Detect leftover impossible IFEval instructions embedded directly in prompt text."""
    if not prompt_text:
        return False
    m = _IMPOSSIBLE_NTH_PARA_PROMPT_RE.search(prompt_text)
    return bool(m and int(m.group(2)) > int(m.group(1)))


def find_ifeval_contradictions(
    items: list[tuple[str, dict[str, Any]]],
    *,
    registry: dict[str, Any] | None = None,
    prompt_text: str | None = None,
) -> list[str]:
    """Return sorted list of provable single- or multi-constraint contradictions in an IFEval prompt.

    Only flags mathematically unsatisfiable combinations (zero valid responses exist) so contradictory
    prompts can be rejected cleanly at dataset-build time rather than sending impossible instructions
    to both the policy and the reward model.
    """
    found: set[str] = set()
    if has_impossible_ifeval_prompt_text(prompt_text):
        found.add("prompt_text_nth_gt_num_paragraphs")

    by_id: dict[str, list[dict[str, Any]]] = {}
    for k, kw in items:
        by_id.setdefault(k, []).append(kw)
        if is_impossible_ifeval_constraint(k, kw):
            found.add(f"single_impossible:{k}")

    def _eval_constraint(ck: str, ckw: dict[str, Any], text: str) -> bool | None:
        hard = _HARDENED_IFEVAL_CHECKERS.get(ck)
        if hard is not None:
            return bool(hard(text, ckw))
        if registry is not None and ck in registry:
            try:
                inst = registry[ck](ck)
                inst.build_description(**ckw)
                return bool(inst.check_following(text))
            except Exception:
                return None
        return None

    # 1. Exact-copy constraints (copy:copy, new:copy_span_idx): test the unique forced string(s)
    if len(items) > 1:
        for copy_k in ("copy:copy", "new:copy_span_idx"):
            if copy_k not in by_id:
                continue
            cands: list[str] = []
            for kw in by_id[copy_k]:
                p = kw.get("prompt_to_repeat")
                if copy_k == "copy:copy" and isinstance(p, str):
                    cands.append(p.strip())
                elif (
                    copy_k == "new:copy_span_idx"
                    and isinstance(p, str)
                    and isinstance(kw.get("n_start"), int)
                    and isinstance(kw.get("n_end"), int)
                ):
                    ns, ne = kw["n_start"], kw["n_end"]
                    cands.extend([p[ns:ne].strip(), p[ns : ne + 1].strip()])
            if not cands:
                found.add(f"exact_copy_impossible:{copy_k}")
                continue
            any_feasible = False
            for cand in set(cands):
                ok_all = True
                for ok, okw in items:
                    if ok == copy_k:
                        continue
                    res = _eval_constraint(ok, okw, cand)
                    if res is False:
                        ok_all = False
                        break
                if ok_all:
                    any_feasible = True
                    break
            if not any_feasible:
                found.add(f"exact_copy_impossible:{copy_k}")

    # 2. Forced-prefix constraint (combination:repeat_prompt): check monotonic prefix violations
    if "combination:repeat_prompt" in by_id and len(items) > 1:
        p2r = str(by_id["combination:repeat_prompt"][0].get("prompt_to_repeat") or "").strip()
        if p2r:
            for k, kw in items:
                if k == "combination:repeat_prompt":
                    continue
                if k == "punctuation:no_comma" and "," in p2r:
                    found.add("repeat_prompt+no_comma")
                elif k == "punctuation:punctuation_dot" and "." in p2r:
                    found.add("repeat_prompt+no_dot")
                elif k == "punctuation:punctuation_exclamation" and "!" in p2r:
                    found.add("repeat_prompt+no_excl")
                elif k == "punctuation:punctuation_question" and "?" in p2r:
                    found.add("repeat_prompt+no_quest")
                elif k in (
                    "detectable_format:square_brackets",
                    "detectable_format:bigram_wrapping",
                    "detectable_format:json_format",
                    "startend:quotation",
                ):
                    found.add(f"repeat_prompt+{k}")
                elif k == "count:count_unique":
                    ws = [w.lower() for w in _IFEVAL_WORD_RE.findall(p2r)]
                    if len(ws) != len(set(ws)):
                        found.add("repeat_prompt+count_unique")
                elif k == "keywords:no_adjacent_consecutive":
                    if not _ifeval_check_no_adjacent_consecutive(p2r, {}):
                        found.add("repeat_prompt+no_adjacent")
                elif k in ("first_word:first_word_answer", "first_word:first_word_sent"):
                    ws = _IFEVAL_WORD_RE.findall(p2r)
                    fw = str(kw.get("first_word") or "").strip().lower()
                    if ws and fw and ws[0].lower() != fw:
                        found.add("repeat_prompt+first_word")
                elif k == "keywords:forbidden_words":
                    fws = kw.get("forbidden_words") or []
                    if any(re.search(r"(?<!\w)" + re.escape(str(w).strip()) + r"(?!\w)", p2r, re.IGNORECASE) for w in fws if str(w).strip()):
                        found.add("repeat_prompt+forbidden_word")
                elif k == "keywords:exclude_word_harder":
                    w = str(kw.get("keyword") or "").strip()
                    if w and _ifeval_whole_word_count(w, p2r) > 0:
                        found.add("repeat_prompt+exclude_word")
                elif k == "keywords:word_once":
                    w = str(kw.get("keyword") or "").strip()
                    if w and _ifeval_whole_word_count(w, p2r) > 1:
                        found.add("repeat_prompt+word_once_exceeded")

    # 3. Case contradictions
    if "change_case:english_capital" in by_id and "change_case:english_lowercase" in by_id:
        found.add("all_caps+all_lower")
    if "change_case:english_lowercase" in by_id:
        for kw in by_id.get("change_case:capital_word_frequency", []):
            if kw.get("capital_relation") == "at least" and (kw.get("capital_frequency") or 0) > 0:
                found.add("all_lower+capital_word_freq")

    # 4. Language contradictions
    for lkw in by_id.get("language:response_language", []):
        lang = str(lkw.get("language") or "").strip().lower()
        if not lang or lang == "en":
            continue
        if "change_case:english_capital" in by_id or "change_case:english_lowercase" in by_id:
            found.add("non_en+english_case")
        if "detectable_format:constrained_response" in by_id:
            found.add("non_en+constrained_response")
        if lang in _IFEVAL_NON_LATIN_LANGS:
            for k, kw in items:
                if k in _IFEVAL_ASCII_WORD_OR_LETTER_CONSTRAINTS:
                    raw_vals = " ".join(
                        " ".join(str(x) for x in v) if isinstance(v, list) else str(v)
                        for kn, v in kw.items()
                        if kn in ("keyword", "keyword1", "keyword2", "keywords", "first_word", "last_word", "phrase", "letter")
                    )
                    if re.search(r"[A-Za-z]", raw_vals):
                        found.add("non_latin_lang+ascii_word_or_letter")
                        break
            for kw in by_id.get("change_case:capital_word_frequency", []):
                if kw.get("capital_relation") == "at least" and (kw.get("capital_frequency") or 0) > 0:
                    found.add("non_latin_lang+capital_word_freq")
            if "keywords:no_adjacent_consecutive" in by_id:
                found.add("non_latin_lang+no_adjacent_consecutive")

    # 5. Punctuation no_dot & constrained_response contradictions
    if "punctuation:punctuation_dot" in by_id:
        for kw in by_id.get("detectable_content:postscript", []):
            if "." in str(kw.get("postscript_marker", "P.S.")):
                found.add("no_dot+postscript_dot")
        if "detectable_format:constrained_response" in by_id:
            found.add("no_dot+constrained_response")
    if "detectable_format:constrained_response" in by_id:
        for k in (
            "change_case:english_capital",
            "change_case:english_lowercase",
            "detectable_format:square_brackets",
            "detectable_format:bigram_wrapping",
        ):
            if k in by_id:
                found.add(f"constrained_response+{k}")

    # 6. Uniqueness vs required repetition
    if "count:count_unique" in by_id:
        for k in ("keywords:start_end", "count:count_increment_word", "copy:repeat_phrase"):
            if k in by_id:
                found.add(f"count_unique+{k}")
        for k in ("keywords:frequency", "keywords:word_count_different_numbers"):
            for kw in by_id.get(k, []):
                if kw.get("relation") == "at least" and (kw.get("frequency") or 0) >= 2:
                    found.add(f"count_unique+{k}>=2")

    # 7. Structural / token-wrapper incompatibilities
    if "detectable_format:square_brackets" in by_id:
        for k in (
            "detectable_format:bigram_wrapping",
            "detectable_format:number_bullet_lists",
            "detectable_format:sentence_hyphens",
            "count:counting_composition",
            "detectable_format:json_format",
        ):
            if k in by_id:
                found.add(f"square_brackets+{k}")
    if "detectable_format:bigram_wrapping" in by_id:
        for k in (
            "detectable_format:json_format",
            "detectable_format:number_bullet_lists",
            "count:counting_composition",
            "detectable_format:sentence_hyphens",
        ):
            if k in by_id:
                found.add(f"bigram_wrapping+{k}")
    if "count:counting_composition" in by_id:
        if "detectable_format:sentence_hyphens" in by_id:
            found.add("counting_composition+sentence_hyphens")
        if "length_constraints:nth_paragraph_first_word" in by_id:
            found.add("counting_composition+nth_paragraph_newline_sep")
        for kw in by_id.get("length_constraints:number_paragraphs", []):
            if kw.get("num_paragraphs") != 3:
                found.add("counting_composition+diff_num_paragraphs")
    if "detectable_format:json_format" in by_id:
        for k in (
            "detectable_format:number_bullet_lists",
            "detectable_format:multiple_sections",
            "count:counting_composition",
            "detectable_content:postscript",
            "startend:quotation",
            "length_constraints:number_paragraphs",
            "length_constraints:nth_paragraph_first_word",
            "detectable_format:sentence_hyphens",
        ):
            if k in by_id:
                found.add(f"json_format+{k}")

    # 8. Direct word & length-range conflicts
    forbidden: set[str] = set()
    for kw in by_id.get("keywords:forbidden_words", []):
        for w in kw.get("forbidden_words") or []:
            forbidden.add(str(w).strip().lower())
    for kw in by_id.get("keywords:exclude_word_harder", []):
        if kw.get("keyword"):
            forbidden.add(str(kw["keyword"]).strip().lower())
    if forbidden:
        required: set[str] = set()
        for k in (
            "keywords:existence",
            "keywords:word_once",
            "keywords:keyword_specific_position",
            "count:count_increment_word",
            "first_word:first_word_answer",
            "first_word:first_word_sent",
            "last_word:last_word_answer",
            "last_word:last_word_sent",
        ):
            for kw in by_id.get(k, []):
                for field in ("keyword", "keyword1", "keyword2", "first_word", "last_word"):
                    if kw.get(field):
                        required.add(str(kw[field]).strip().lower())
                for w in kw.get("keywords") or []:
                    required.add(str(w).strip().lower())
        for k in ("keywords:frequency", "keywords:word_count_different_numbers"):
            for kw in by_id.get(k, []):
                if kw.get("relation") == "at least" and (kw.get("frequency") or 0) > 0 and kw.get("keyword"):
                    required.add(str(kw["keyword"]).strip().lower())
        if forbidden & required:
            found.add("forbidden_and_required_same_word")

    fws = {
        str(kw["first_word"]).strip().lower()
        for k in ("first_word:first_word_answer", "first_word:first_word_sent")
        for kw in by_id.get(k, [])
        if kw.get("first_word")
    }
    if len(fws) > 1:
        found.add("conflicting_first_word")
    lws = {
        str(kw["last_word"]).strip().lower()
        for k in ("last_word:last_word_answer", "last_word:last_word_sent")
        for kw in by_id.get(k, [])
        if kw.get("last_word")
    }
    if len(lws) > 1:
        found.add("conflicting_last_word")

    w_min, w_max = 0, 10**9
    for kw in by_id.get("length_constraints:number_words", []):
        rel, n = kw.get("relation"), kw.get("num_words")
        if isinstance(n, int):
            if rel == "at least":
                w_min = max(w_min, n)
            elif rel == "less than":
                w_max = min(w_max, n)
    if w_min >= w_max:
        found.add("word_count_impossible_range")
    s_min, s_max = 0, 10**9
    for kw in by_id.get("length_constraints:number_sentences", []):
        rel, n = kw.get("relation"), kw.get("num_sentences")
        if isinstance(n, int):
            if rel == "at least":
                s_min = max(s_min, n)
            elif rel == "less than":
                s_max = min(s_max, n)
    if s_min >= s_max:
        found.add("sent_count_impossible_range")

    return sorted(found)


def filter_contradictory_ifeval_constraints(
    items: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Drop single impossible constraints and mutually impossible multi-constraint pairs.

    Examples present in Dolci / IF_multi_constraints_upto5:
    - ``english_capital`` + ``english_lowercase`` (ALL CAPS and no capitals simultaneously)
    - ``english_lowercase`` + ``capital_word_frequency(at least N > 0)``
    - ``punctuation_dot`` (no '.') + ``postscript`` with marker containing '.' (e.g. ``P.S.``)
    - ``punctuation_dot`` (no '.') + ``constrained_response`` (all 3 options end with '.')
    - ``response_language(lang != 'en')`` + ``english_capital`` / ``english_lowercase``
    - ``response_language(non-Latin script)`` + English word / ASCII letter constraints
    """
    valid: list[tuple[str, dict[str, Any]]] = [
        (k, kw) for k, kw in items if not is_impossible_ifeval_constraint(k, kw)
    ]
    if len(valid) < 2:
        return valid

    drop_indices: set[int] = set()
    by_id: dict[str, list[int]] = {}
    for idx, (k, _) in enumerate(valid):
        by_id.setdefault(k, []).append(idx)

    # 1. ALL CAPS + ALL LOWERCASE
    if "change_case:english_capital" in by_id and "change_case:english_lowercase" in by_id:
        drop_indices.update(by_id["change_case:english_capital"])
        drop_indices.update(by_id["change_case:english_lowercase"])

    # 2. ALL LOWERCASE + at least N > 0 ALL-CAPS words
    if "change_case:english_lowercase" in by_id and "change_case:capital_word_frequency" in by_id:
        for c_idx in by_id["change_case:capital_word_frequency"]:
            ckw = valid[c_idx][1]
            if ckw.get("capital_relation") == "at least" and (ckw.get("capital_frequency") or 0) > 0:
                drop_indices.update(by_id["change_case:english_lowercase"])
                drop_indices.add(c_idx)

    # 3. No '.' + P.S./P.P.S postscript or constrained_response ("My answer is yes/no/maybe.")
    if "punctuation:punctuation_dot" in by_id:
        for p_idx in by_id.get("detectable_content:postscript", []):
            marker = str(valid[p_idx][1].get("postscript_marker", "P.S."))
            if "." in marker:
                drop_indices.update(by_id["punctuation:punctuation_dot"])
                drop_indices.add(p_idx)
        if "detectable_format:constrained_response" in by_id:
            drop_indices.update(by_id["punctuation:punctuation_dot"])
            drop_indices.update(by_id["detectable_format:constrained_response"])

    # 4. Non-English response_language + English-only case or (for non-Latin scripts) English keyword/letter checks
    for l_idx in by_id.get("language:response_language", []):
        lang = str(valid[l_idx][1].get("language") or "").strip().lower()
        if not lang or lang == "en":
            continue
        for c_key in ("change_case:english_capital", "change_case:english_lowercase"):
            if c_key in by_id:
                drop_indices.add(l_idx)
                drop_indices.update(by_id[c_key])
        if lang in _IFEVAL_NON_LATIN_LANGS:
            for c_idx, (c_key, c_kw) in enumerate(valid):
                if c_key not in _IFEVAL_ASCII_WORD_OR_LETTER_CONSTRAINTS:
                    continue
                # Verify the constraint actually asks for ASCII Latin words/letters (not native script)
                raw_vals = " ".join(
                    " ".join(str(x) for x in v) if isinstance(v, list) else str(v)
                    for k_name, v in c_kw.items()
                    if k_name in ("keyword", "keyword1", "keyword2", "keywords", "first_word", "last_word", "phrase", "letter")
                )
                if re.search(r"[A-Za-z]", raw_vals):
                    drop_indices.add(l_idx)
                    drop_indices.add(c_idx)

    return [item for idx, item in enumerate(valid) if idx not in drop_indices]


def _ifeval_split_sentences(text: str) -> list[str]:
    try:
        from prelude_rl_envs.IFEvalG import instructions_util

        return instructions_util.split_into_sentences(text)
    except Exception:
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        return parts


def _detect_ifeval_lang(text: str) -> str | None:
    """Deterministic, thread-safe ISO-639-1 language detection; returns None on undetectable/symbol-only text."""
    try:
        import langdetect
    except Exception:
        return None
    sample = text.strip()
    if not sample or not any(ch.isalpha() for ch in sample):
        return None
    with _LANGDETECT_LOCK:
        try:
            langdetect.DetectorFactory.seed = 0
            code = str(langdetect.detect(sample)).lower()
        except Exception:
            return None
    if code.startswith("zh"):
        return "zh"
    return code


def _ifeval_is_english_text(text: str) -> bool:
    """Check English language robustly for both short answers (e.g. 'YES', 'NO') and ALL-CAPS prose."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    latin_letters = [ch for ch in letters if "A" <= ch <= "Z" or "a" <= ch <= "z"]
    # Short pure-ASCII answers (e.g. "YES", "NO", "NO SENIOR\nYES SENIOR") are misclassified by langdetect
    if len(latin_letters) == len(letters):
        if len(letters) < 25:
            return True
        uniq_words = {w.lower() for w in re.findall(r"[A-Za-z]+", text)}
        if sum(len(w) for w in uniq_words) < 25:
            return True
    detected = _detect_ifeval_lang(text.lower())
    return detected == "en"


_OUTER_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*[ \t]*\r?\n([\s\S]*?)\r?\n[ \t]*```\s*$")


def _strip_outer_fence_for_case(value: str) -> str:
    m = _OUTER_FENCE_RE.match(value)
    return m.group(1) if m else value


def _ifeval_check_english_capital(value: str, kw: dict[str, Any]) -> bool:
    del kw
    inner = _strip_outer_fence_for_case(value)
    return bool(inner.isupper()) and _ifeval_is_english_text(inner)


def _ifeval_check_english_lowercase(value: str, kw: dict[str, Any]) -> bool:
    del kw
    inner = _strip_outer_fence_for_case(value)
    return bool(inner.islower()) and _ifeval_is_english_text(inner)


def _ifeval_check_response_language(value: str, kw: dict[str, Any]) -> bool:
    lang = str(kw.get("language") or "").strip().lower()
    if not lang:
        return False
    if lang == "en":
        return _ifeval_is_english_text(value)
    detected = _detect_ifeval_lang(value)
    if detected is None:
        return False
    return detected == lang


def _ifeval_check_palindrome(value: str, kw: dict[str, Any]) -> bool:
    del kw
    words = re.findall(r"[^\W_]+", value.lower())
    if any(len(w) >= 3 and w.isalpha() and w == w[::-1] for w in words):
        return True
    # Also accept classic multi-word phrase/sentence palindromes (e.g., "A man, a plan, a canal, Panama")
    # when appearing as a standalone sentence/clause or quoted span (not arbitrary letter substrings).
    candidates = re.split(r"[.!?\n;:]+", value)
    candidates.extend(re.findall(r"\"([^\"\n]{5,160})\"", value))
    candidates.extend(re.findall(r"'([^'\n]{5,160})'", value))
    for span in candidates:
        letters = "".join(ch for ch in span.lower() if ch.isalpha())
        if len(letters) >= 5 and letters == letters[::-1]:
            return True
    return False


def _ifeval_check_count_unique(value: str, kw: dict[str, Any]) -> bool:
    del kw
    words = [w.lower() for w in _IFEVAL_WORD_RE.findall(value)]
    return bool(words) and len(words) == len(set(words))


def _ifeval_check_counting_composition(value: str, kw: dict[str, Any]) -> bool:
    n_sent = kw.get("n_sent")
    n_words = kw.get("n_words")
    if not isinstance(n_sent, int) or not isinstance(n_words, int):
        return False
    # Accept both "* * *" (what the prompt instructs) and "***"
    raw_paras = re.split(r"\s*\*\s*\*\s*\*\s*", value)
    paras: list[str] = []
    for idx, p in enumerate(raw_paras):
        if not p.strip():
            if idx == 0 or idx == len(raw_paras) - 1:
                continue
            return False
        paras.append(p.strip())
    if len(paras) != 3:
        return False
    for p in paras:
        sents = _ifeval_split_sentences(p)
        if len(sents) != n_sent:
            return False
        for sent in sents:
            if len(_IFEVAL_WORD_RE.findall(sent)) != n_words:
                return False
    return True


def _ifeval_check_keyword_specific_position(value: str, kw: dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").strip().lower()
    n = kw.get("n")
    m = kw.get("m")
    if not keyword or not isinstance(n, int) or not isinstance(m, int) or n < 1 or m < 1:
        return False
    sents = _ifeval_split_sentences(value)
    if len(sents) < n:
        return False
    words = _IFEVAL_WORD_RE.findall(sents[n - 1])
    if len(words) < m:
        return False
    return words[m - 1].lower() == keyword


def _ifeval_whole_word_count(keyword: str, text: str) -> int:
    k = keyword.strip()
    if not k:
        return 0
    return len(re.findall(r"(?<!\w)" + re.escape(k) + r"(?!\w)", text, flags=re.IGNORECASE))


def _ifeval_check_word_once(value: str, kw: dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").strip()
    return bool(keyword) and _ifeval_whole_word_count(keyword, value) == 1


def _ifeval_check_count_increment_word(value: str, kw: dict[str, Any]) -> bool:
    k1 = str(kw.get("keyword1") or "").strip()
    k2 = str(kw.get("keyword2") or "").strip()
    if not k1 or not k2:
        return False
    return _ifeval_whole_word_count(k1, value) == 1 and _ifeval_whole_word_count(k2, value) == 2


def _ifeval_check_keyword_freq_whole_word(value: str, kw: dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").strip()
    freq = kw.get("frequency")
    rel = kw.get("relation")
    if not keyword or not isinstance(freq, (int, float)) or rel not in ("less than", "at least"):
        return False
    cnt = _ifeval_whole_word_count(keyword, value)
    return cnt < freq if rel == "less than" else cnt >= freq


def _ifeval_check_keyword_existence(value: str, kw: dict[str, Any]) -> bool:
    keywords = kw.get("keywords") or []
    if not keywords:
        return False
    return all(re.search(re.escape(str(k).strip()), value, flags=re.IGNORECASE) for k in keywords)


def _ifeval_check_exclude_word_harder(value: str, kw: dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").strip()
    if not keyword:
        return False
    return _ifeval_whole_word_count(keyword, value) == 0


def _ifeval_check_square_brackets(value: str, kw: dict[str, Any]) -> bool:
    del kw
    words = value.split()
    if not words:
        return False
    return all(bool(re.fullmatch(r"[\"'(\u201c\u2018]*\[[^\[\]\s]+\][\"')\u201d\u2019.,!?;:]*", w)) for w in words)


def _ifeval_check_bigram_wrapping(value: str, kw: dict[str, Any]) -> bool:
    del kw
    words = value.split()
    if len(words) < 2:
        return False
    for i in range(0, len(words) - 1, 2):
        w1 = words[i].lstrip("\"'(\u201c\u2018")
        w2 = words[i + 1].rstrip("\"')\u201d\u2019.,!?;:")
        if not (w1.startswith("<<") and w2.endswith(">>")):
            return False
    return True


def _ifeval_check_sentence_hyphens(value: str, kw: dict[str, Any]) -> bool:
    del kw
    stripped = value.strip()
    if not stripped:
        return False
    # Sentences must be joined directly by '-' with no surrounding spaces (preserving hyphenated words like well-known)
    if re.search(r"[.!?]\s+-\s*|[.!?]\s*-\s+", stripped):
        return False
    parts = re.split(r"(?<=[.!?])-(?=\S)", stripped)
    if len(parts) < 2:
        return False
    for part in parts:
        if part != part.strip() or not part:
            return False
        if len(_ifeval_split_sentences(part)) != 1:
            return False
    return True


def _ifeval_check_copy_span_idx(value: str, kw: dict[str, Any]) -> bool:
    p2r = kw.get("prompt_to_repeat")
    ns = kw.get("n_start")
    ne = kw.get("n_end")
    if not isinstance(p2r, str) or not isinstance(ns, int) or not isinstance(ne, int):
        return False
    ans_norm = value.strip().lower()
    # Accept both inclusive [n_start : n_end + 1] (prompt says "and including") and exclusive [n_start : n_end]
    excl = p2r[ns:ne].strip().lower()
    incl = p2r[ns : ne + 1].strip().lower()
    return bool(ans_norm) and ans_norm in {excl, incl}


def _ifeval_check_repeat_phrase(value: str, kw: dict[str, Any]) -> bool:
    phrase = str(kw.get("phrase") or "").strip()
    small_n = kw.get("small_n")
    if not phrase or not isinstance(small_n, int):
        return False
    ref = [w.lower() for w in _IFEVAL_WORD_RE.findall(phrase)]
    words = [w.lower() for w in _IFEVAL_WORD_RE.findall(value)]
    L = len(ref)
    if L < 3 or len(words) < L:
        return False
    valid_hits = 0
    near_attempts = 0
    max_near_diffs = 2 if L >= 5 else 1
    for i in range(len(words) - L + 1):
        win = words[i : i + L]
        diffs = sum(a != b for a, b in zip(win, ref))
        if diffs == 0:
            continue
        if diffs <= max_near_diffs:
            near_attempts += 1
            if diffs == 1 and win[0] == ref[0] and win[-1] == ref[-1]:
                valid_hits += 1
    return valid_hits == small_n and near_attempts == small_n


def _ifeval_check_bullet_lists(value: str, kw: dict[str, Any]) -> bool:
    num_bullets = kw.get("num_bullets")
    if not isinstance(num_bullets, int):
        return False
    # Match genuine markdown bullets (* item or - item), excluding horizontal dividers (* * *, ---) and *italic*
    bullets = [
        line
        for line in value.splitlines()
        if re.match(r"^\s*[\*\-]\s+\S", line)
        and not re.match(r"^\s*(?:\*(?:\s*\*){2,}|-(?:\s*-){2,})\s*$", line)
    ]
    return len(bullets) == num_bullets


def _ifeval_check_highlighted_sections(value: str, kw: dict[str, Any]) -> bool:
    num_highlights = kw.get("num_highlights")
    if not isinstance(num_highlights, int):
        return False
    # Ignore horizontal dividers (* * *), strip leading bullet "*" only when unbalanced with single "*" on that line,
    # and match **...** before *...* so bold spans are never double-counted.
    cleaned_lines: list[str] = []
    for line in value.splitlines():
        if re.match(r"^\s*\*(?:\s*\*){2,}\s*$", line):
            continue
        if re.match(r"^\s*\*\s+\S", line):
            no_bold = re.sub(r"\*\*[^\n\*]+\*\*", "", line)
            if no_bold.count("*") % 2 == 1:
                line = re.sub(r"^\s*\*\s+", "", line, count=1)
        cleaned_lines.append(line)
    spans = re.findall(r"\*\*[^\n\*]+\*\*|\*[^\n\*]+\*", "\n".join(cleaned_lines))
    count = sum(1 for sp in spans if sp.strip("*").strip())
    return count >= num_highlights


def _ifeval_check_postscript(value: str, kw: dict[str, Any]) -> bool:
    marker = str(kw.get("postscript_marker") or "P.S.").strip()
    low = value.lower()
    if marker.upper() in ("P.P.S", "P.P.S."):
        pat = r"(?:^|\n|\s)p\.\s?p\.\s?s\.?(?:\s|$|[:\-])"
    elif marker.upper() in ("P.S.", "P.S"):
        pat = r"(?:^|\n|\s)p\.\s?s\.?(?:\s|$|[:\-])"
    else:
        pat = r"(?:^|\n|\s)" + re.escape(marker.lower()) + r"(?:\b|\s|$|[:\-])"
    return bool(re.search(pat, low))


def _ifeval_check_placeholders(value: str, kw: dict[str, Any]) -> bool:
    num_ph = kw.get("num_placeholders")
    if not isinstance(num_ph, int):
        return False
    # Exclude markdown links [text](url) and empty brackets []
    no_links = re.sub(r"\[[^\[\]\n]+\]\([^)\n]+\)", "", value)
    placeholders = [m for m in re.findall(r"\[[^\[\]\n]+\]", no_links) if m[1:-1].strip()]
    return len(placeholders) >= num_ph


def _ifeval_check_multiple_sections(value: str, kw: dict[str, Any]) -> bool:
    splitter = str(kw.get("section_spliter") or "").strip()
    num_sections = kw.get("num_sections")
    if not splitter or not isinstance(num_sections, int):
        return False
    # Anchor section markers to line/heading starts so mid-sentence "in Paragraph 1" isn't counted
    headers = re.findall(
        r"(?:^|\n)\s*(?:#+\s*)?(?:\*\*|\*)?" + re.escape(splitter) + r"\s*\d+\b",
        value,
    )
    return len(headers) >= num_sections


def _ifeval_check_nth_paragraph_first_word(value: str, kw: dict[str, Any]) -> bool:
    num_p = kw.get("num_paragraphs")
    nth = kw.get("nth_paragraph")
    fw = str(kw.get("first_word") or "").strip().lower()
    if not isinstance(num_p, int) or not isinstance(nth, int) or not fw or nth < 1 or nth > num_p:
        return False
    paras = [p.strip() for p in re.split(r"\n\n+", value) if p.strip()]
    if len(paras) != num_p:
        return False
    words = _IFEVAL_WORD_RE.findall(paras[nth - 1])
    return bool(words) and words[0].lower() == fw


def _ifeval_check_first_word_answer(value: str, kw: dict[str, Any]) -> bool:
    fw = str(kw.get("first_word") or "").strip().lower()
    words = _IFEVAL_WORD_RE.findall(value)
    return bool(fw) and bool(words) and words[0].lower() == fw


def _ifeval_check_first_word_sent(value: str, kw: dict[str, Any]) -> bool:
    fw = str(kw.get("first_word") or "").strip().lower()
    if not fw:
        return False
    sents = _ifeval_split_sentences(value)
    if not sents:
        return False
    for s in sents:
        words = _IFEVAL_WORD_RE.findall(s)
        if not words or words[0].lower() != fw:
            return False
    return True


def _ifeval_check_last_word_answer(value: str, kw: dict[str, Any]) -> bool:
    lw = str(kw.get("last_word") or "").strip().lower()
    words = _IFEVAL_WORD_RE.findall(value)
    return bool(lw) and bool(words) and words[-1].lower() == lw


def _ifeval_check_last_word_sent(value: str, kw: dict[str, Any]) -> bool:
    lw = str(kw.get("last_word") or "").strip().lower()
    if not lw:
        return False
    sents = _ifeval_split_sentences(value)
    if not sents:
        return False
    for s in sents:
        words = _IFEVAL_WORD_RE.findall(s)
        if not words or words[-1].lower() != lw:
            return False
    return True


def _ifeval_check_start_end(value: str, kw: dict[str, Any]) -> bool:
    del kw
    stripped = value.strip()
    # Prompt: "(do not write anything after the last word, not even punctuation)"
    if not stripped or not re.search(r"[^\W_]$", stripped):
        return False
    words = _IFEVAL_WORD_RE.findall(stripped)
    return len(words) >= 2 and words[0].lower() == words[-1].lower()


def _ifeval_check_no_adjacent_consecutive(value: str, kw: dict[str, Any]) -> bool:
    del kw
    # Extract leading alphabetic letter of each word (skipping pure numbers/symbols like "1.", "2.", "*")
    letters: list[str] = []
    for tok in value.split():
        m = re.search(r"[A-Za-z]", tok)
        if m:
            letters.append(m.group(0).lower())
    if not letters:
        return False
    for i in range(len(letters) - 1):
        if ord(letters[i + 1]) - ord(letters[i]) == 1:
            return False
    return True


_HARDENED_IFEVAL_CHECKERS: dict[str, Callable[[str, dict[str, Any]], bool]] = {
    "change_case:english_capital": _ifeval_check_english_capital,
    "change_case:english_lowercase": _ifeval_check_english_lowercase,
    "language:response_language": _ifeval_check_response_language,
    "keywords:palindrome": _ifeval_check_palindrome,
    "count:count_unique": _ifeval_check_count_unique,
    "count:counting_composition": _ifeval_check_counting_composition,
    "keywords:keyword_specific_position": _ifeval_check_keyword_specific_position,
    "keywords:word_once": _ifeval_check_word_once,
    "count:count_increment_word": _ifeval_check_count_increment_word,
    "keywords:word_count_different_numbers": _ifeval_check_keyword_freq_whole_word,
    "keywords:frequency": _ifeval_check_keyword_freq_whole_word,
    "keywords:existence": _ifeval_check_keyword_existence,
    "keywords:exclude_word_harder": _ifeval_check_exclude_word_harder,
    "detectable_format:square_brackets": _ifeval_check_square_brackets,
    "detectable_format:bigram_wrapping": _ifeval_check_bigram_wrapping,
    "detectable_format:sentence_hyphens": _ifeval_check_sentence_hyphens,
    "new:copy_span_idx": _ifeval_check_copy_span_idx,
    "copy:repeat_phrase": _ifeval_check_repeat_phrase,
    "detectable_format:number_bullet_lists": _ifeval_check_bullet_lists,
    "detectable_format:number_highlighted_sections": _ifeval_check_highlighted_sections,
    "detectable_content:postscript": _ifeval_check_postscript,
    "detectable_content:number_placeholders": _ifeval_check_placeholders,
    "detectable_format:multiple_sections": _ifeval_check_multiple_sections,
    "length_constraints:nth_paragraph_first_word": _ifeval_check_nth_paragraph_first_word,
    "first_word:first_word_answer": _ifeval_check_first_word_answer,
    "first_word:first_word_sent": _ifeval_check_first_word_sent,
    "last_word:last_word_answer": _ifeval_check_last_word_answer,
    "last_word:last_word_sent": _ifeval_check_last_word_sent,
    "keywords:start_end": _ifeval_check_start_end,
    "keywords:no_adjacent_consecutive": _ifeval_check_no_adjacent_consecutive,
}


def _parse_ifeval_constraint(label: Any) -> dict[str, Any]:
    constraint = label
    if isinstance(constraint, str):
        try:
            constraint = json.loads(constraint)
        except json.JSONDecodeError:
            constraint = ast.literal_eval(constraint)
    if isinstance(constraint, list):
        constraint = constraint[0]
    if isinstance(constraint, str):
        constraint = json.loads(constraint)
    if not isinstance(constraint, dict):
        raise ValueError(f"Expected dict IFEval constraint, got {type(constraint).__name__}")
    return constraint


def _active_ifeval_constraints(
    label: Any,
    *,
    registry: dict[str, Any] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Parse, normalize, and filter impossible/contradictory IFEvalG constraints from ``label``."""
    if registry is None:
        from prelude_rl_envs.IFEvalG import instructions_registry

        registry = instructions_registry.INSTRUCTION_DICT
    constraint = _parse_ifeval_constraint(label)
    inst_ids = constraint.get("instruction_id") or constraint.get("instruction_ids") or []
    raw_kwargs = constraint.get("kwargs")
    if raw_kwargs is None:
        raw_kwargs = constraint.get("if_kwargs")
    if isinstance(raw_kwargs, str):
        raw_kwargs = json.loads(raw_kwargs)
    if raw_kwargs is None:
        raw_kwargs = [{}] * len(inst_ids)

    normalized: list[tuple[str, dict[str, Any]]] = []
    for key, kw in zip(inst_ids, raw_kwargs):
        if registry.get(key) is None and key not in _HARDENED_IFEVAL_CHECKERS:
            continue
        clean_kw = normalize_ifeval_kwargs(key, kw if isinstance(kw, dict) else None)
        normalized.append((key, clean_kw))
    return filter_contradictory_ifeval_constraints(normalized)


def score_ifeval_constraints(
    answer: str,
    label: Any,
    *,
    registry: dict[str, Any] | None = None,
) -> tuple[float, int, int, int]:
    """Evaluate hardened IFEvalG constraints on ``answer``.

    Filters single impossible constraints and mutually contradictory constraint pairs, applies hardened
    checkers for upstream IFEvalG bugs, and falls back to ``registry`` for remaining constraints.
    Returns ``(fraction_passed, strict_all_passed, passed_count, total_count)``.
    """
    if registry is None:
        from prelude_rl_envs.IFEvalG import instructions_registry

        registry = instructions_registry.INSTRUCTION_DICT
    active = _active_ifeval_constraints(label, registry=registry)
    if not active:
        return 0.0, 0, 0, 0

    scores: list[float] = []
    for key, clean_kw in active:
        hardened = _HARDENED_IFEVAL_CHECKERS.get(key)
        if hardened is not None:
            scores.append(1.0 if hardened(answer, clean_kw) else 0.0)
            continue
        cls = registry.get(key)
        if cls is None:
            continue
        instruction = cls(key)
        instruction.build_description(**clean_kw)
        scores.append(1.0 if instruction.check_following(answer) else 0.0)
    if not scores:
        return 0.0, 0, 0, 0
    passed = int(sum(scores))
    total = len(scores)
    return passed / total, int(passed == total), passed, total


def extract_python_code_block(answer: str) -> str:
    """The last fenced block of an already-cleaned answer (whatever its language tag), else the whole answer.

    TMAX's rule. ``extract_python_program`` falls back to it when it finds no fenced block of Python code.
    """
    matches = re.findall(r"```(?:python)?\s*(.*?)```", answer, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return answer.strip()


_FENCE_LINE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})[ \t]*([^\n]*)$")
_PYTHON_FENCE_TAGS = frozenset({"python", "py", "ipython"})
_ANSWER_CODE_FILENAME = "<oellm-code-answer>"
_ANSWER_CODE_MODULE_RE = re.escape(_ANSWER_CODE_FILENAME)
_BUILTIN_NAMES = frozenset(dir(builtins))


def _fenced_blocks(text: str) -> list[tuple[str, str]]:
    """``(language tag, body)`` of the fenced code blocks of a Markdown text, read the way a renderer reads them.

    A fence is a line of three or more backticks (or tildes), optionally followed by a language tag. The block ends
    at a line with at least as many of the same character and nothing else, or at the end of the text. The tag is
    lower-cased and cut to its leading letters (``Python3`` -> ``python``). The body of an indented fence (a block
    inside a list item) loses that indentation; otherwise the body is the text as written.
    """
    blocks: list[tuple[str, str]] = []
    fence: str | None = None
    tag, indent, body = "", "", []

    def close() -> None:
        lines = body
        if indent:   # drop the fence's own indentation, and no more than that, from every line
            lines = [ln[len(indent):] if ln.startswith(indent) else ln.lstrip(" \t") if len(ln) - len(ln.lstrip(" \t")) < len(indent) else ln for ln in body]
        blocks.append((tag, "\n".join(lines).strip("\n")))

    for raw in text.split("\n"):
        line = raw.rstrip("\r")
        match = _FENCE_LINE_RE.match(line)
        if fence is None:
            if match and not (match.group(2)[0] == "`" and "`" in match.group(3)):
                indent, fence = match.group(1), match.group(2)
                word = re.match(r"[\s{.]*([A-Za-z]*)", match.group(3))
                tag, body = (word.group(1).lower() if word else ""), []
        elif match and match.group(2)[0] == fence[0] and len(match.group(2)) >= len(fence) and not match.group(3).strip():
            close()
            fence = None
        else:
            body.append(line)
    if fence is not None:
        close()
    return blocks


def _parse_python(code: str) -> ast.Module | None:
    """The syntax tree of ``code``, or None when it is not valid Python."""
    # Model-written code is full of "\d" in plain strings: keep those warnings out of the actors' logs. Set on
    # every call (it replaces its own entry): a library's later filter or catch_warnings would undo a single call.
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=_ANSWER_CODE_MODULE_RE)
    try:
        return ast.parse(code, filename=_ANSWER_CODE_FILENAME)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _does_something(tree: ast.Module) -> bool:
    """False for a block that only holds literals and names: sample output such as ``[1, 2, 3]`` or ``True``."""
    effects = (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)
    return any(
        not isinstance(stmt, ast.Expr) or any(isinstance(node, effects) for node in ast.walk(stmt))
        for stmt in tree.body
    )


def _target_names(target: ast.AST | None) -> set[str]:
    return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)} if target is not None else set()


def _module_level_names(tree: ast.Module) -> tuple[set[str], set[str], bool]:
    """Names a block binds at module level (also inside ``if``, ``try``, ``with`` and loops there) ->
    ``(defined, imported, star)``: by ``def``/``class``/assignment, by import, and whether it has a star import
    (which binds names that cannot be read off the code)."""
    names: set[str] = set()
    imported: set[str] = set()
    star = False
    try_types = (ast.Try, getattr(ast, "TryStar", ast.Try))

    def visit(stmts: list[ast.stmt]) -> None:
        nonlocal star
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(stmt.name)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    if alias.name == "*":
                        star = True
                    else:
                        imported.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    names.update(_target_names(target))
            elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
                names.update(_target_names(stmt.target))
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                names.update(_target_names(stmt.target))
                visit(stmt.body)
                visit(stmt.orelse)
            elif isinstance(stmt, (ast.If, ast.While)):
                visit(stmt.body)
                visit(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    names.update(_target_names(item.optional_vars))
                visit(stmt.body)
            elif isinstance(stmt, try_types):
                visit(stmt.body)
                for handler in stmt.handlers:
                    visit(handler.body)
                visit(stmt.orelse)
                visit(stmt.finalbody)

    visit(tree.body)
    return names, imported - names, star


def _names_needed(tree: ast.AST) -> set[str]:
    """Names that a piece of code reads but does not bind itself and that are not builtins."""
    read: set[str] = set()
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            if node.name != "*":
                bound.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            if node.rest:
                bound.add(node.rest)
    return read - bound - _BUILTIN_NAMES


def extract_python_program(answer: str, tests: Any = None, *, stdio: bool = False) -> tuple[str, str]:
    """The program to run for a code task -> ``(program, how)``; ``how`` goes into the verdict's detail.

    An answer often holds more than the solution: a usage example after it, sample output, shell commands, an
    earlier draft. TMAX runs the last fenced block, which fails every correct answer that ends with an example
    (4% of the code answers of the first canaries). Here:

    1. The candidates are the fenced blocks that are Python code: tagged ``python``/``py`` or untagged, valid
       syntax, and doing something (a block with only literals, such as ``[1, 2, 3]``, is sample output).
    2. One candidate: it is the program.
    3. Several, function task (``tests`` are assert statements): the program starts from the last block that
       defines each name the tests use (the function under test; without such a block, the last block with a
       ``def`` or ``class``). Several, stdin task: it starts from the last candidate.
    4. Blocks that define a name the chosen blocks read but do not define (helpers, imports, constants) are added,
       repeatedly, and the chosen blocks are joined in the order of the answer. Usage examples, earlier drafts and
       the model's own test calls are left out, because nothing needs them.
    5. No candidate (no fences, or none with Python code): TMAX's rule, ``extract_python_code_block``.

    One program per answer is run, never several alternatives: an answer cannot gain from listing variants.
    """
    blocks: list[tuple[str, ast.Module]] = []
    for tag, code in _fenced_blocks(answer):
        if tag and tag not in _PYTHON_FENCE_TAGS:
            continue
        tree = _parse_python(code)
        if tree is not None and _does_something(tree):
            blocks.append((code, tree))
    if not blocks:
        return extract_python_code_block(answer), "legacy"
    if len(blocks) == 1:
        return blocks[0][0], "1/1"

    bound = [_module_level_names(tree) for _, tree in blocks]

    def last_block_binding(name: str, skip: int = -1) -> int | None:
        # a definition counts before an import: an example's "from solution import f" does not define f
        for how in (0, 1):
            for index in range(len(blocks) - 1, -1, -1):
                if index != skip and name in bound[index][how]:
                    return index
        return None

    chosen: set[int] = set()
    if not stdio and isinstance(tests, list):
        wanted: set[str] = set()
        for test in tests[:64]:
            tree = _parse_python(test) if isinstance(test, str) else None
            if tree is not None:
                wanted |= _names_needed(tree)
        chosen = {index for index in map(last_block_binding, sorted(wanted)) if index is not None}
    if not chosen:
        with_defs = [
            index for index, (_, tree) in enumerate(blocks)
            if any(isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for stmt in tree.body)
        ]
        chosen = {with_defs[-1] if with_defs and not stdio else len(blocks) - 1}

    todo = sorted(chosen)
    while todo:
        index = todo.pop()
        for name in sorted(_names_needed(blocks[index][1])):
            provider = last_block_binding(name, skip=index)
            # a name nobody binds by name may come from a star import
            providers = [provider] if provider is not None else [i for i, names in enumerate(bound) if names[2]]
            for other in providers:
                if other not in chosen:
                    chosen.add(other)
                    todo.append(other)
    program = "\n\n".join(blocks[index][0] for index in sorted(chosen))
    return program, f"{len(chosen)}/{len(blocks)}"


class CodeApiError(RuntimeError):
    """The code server gave no verdict: connection error, timeout, HTTP 5xx or a malformed reply, after retries."""


class CodeTestsError(ValueError):
    """A code row whose tests are missing or unreadable, or a request the code server rejected: a data error."""


CODE_UNKNOWN_TEST_COUNT = 64  # assumed for compressed test strings, which only the server decodes
_CODE_API_STATS = {"failed_requests": 0}
_CODE_API_STATS_LOCK = threading.Lock()

_CODE_HTTP_SESSION: Any = None


def _get_code_http_session() -> Any:
    global _CODE_HTTP_SESSION
    if _CODE_HTTP_SESSION is None:
        import requests

        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=64,
            pool_maxsize=64,
            max_retries=requests.adapters.Retry(total=2, backoff_factor=0.2, status_forcelist=[502, 503, 504]),
        )
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _CODE_HTTP_SESSION = session
    return _CODE_HTTP_SESSION


def _decode_code_tests(ground_truth: Any) -> Any:
    """The tests of a code row: a non-empty list, or a compressed string that only the code server decodes.

    Accepts a ``list`` of assertions (``code``) or of ``{"input", "output"}`` dicts (``code_stdio``), a JSON string
    of such a list, or a ``base64+zlib+pickle`` string (``open_instruct.code_utils.code_utils.decode_tests``).
    Raises ``CodeTestsError`` when there are none.
    """
    tests = ground_truth
    if isinstance(tests, str):
        stripped = tests.strip()
        if stripped and not stripped.startswith("["):
            return stripped
        try:
            tests = json.loads(stripped)
        except json.JSONDecodeError:
            try:
                tests = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                raise CodeTestsError(f"unreadable code tests: {stripped[:80]!r}") from None
    if not isinstance(tests, list) or not tests:
        raise CodeTestsError("code row without tests")
    return tests


def _code_request_timeout(tests: Any, max_exec: float, stdio: bool) -> float:
    """Read timeout of one request: the longest the server may rightly need, plus time to wait for a free worker.

    The server runs the tests one after the other and gives each ``max_exec`` seconds (whole seconds for stdin
    tests, plus 5 s for the program), so a program that hangs in every test is answered after ``n * max_exec``
    seconds. That answer is a verdict (failed); a shorter client timeout would report it as a server error.
    """
    count = len(tests) if isinstance(tests, list) else CODE_UNKNOWN_TEST_COUNT
    per_test = float(math.ceil(max_exec)) if stdio else max_exec + 0.5
    return count * per_test + (5.0 if stdio else 0.0) + _rm_env("OELLM_CODE_API_QUEUE_SECONDS", 60.0)


def _post_code_tests(url: str, payload: dict[str, Any], timeout: float) -> tuple[list[Any], int]:
    """POST one program to the code server -> (one result per test, failed attempts before the answer).

    Running tests has no side effects, so a failed request is simply sent again: after a connection error, a
    timeout, an HTTP 5xx or a reply without one result per test, up to ``OELLM_CODE_API_RETRIES`` (2) more times.
    Each request uses its own connection: a kept-alive connection stays with one server worker, which runs one
    program at a time, so a request would wait for that worker while the others are idle.
    Raises ``CodeApiError`` when no attempt got a verdict, and ``CodeTestsError`` for an HTTP 4xx or when the
    server finds no tests in the request (sending it again cannot help).
    """
    import logging

    log = logging.getLogger("oellm_rlvr.reward_model")
    tests = payload["tests"]
    expected = len(tests) if isinstance(tests, list) else None
    attempts = 1 + max(0, int(_rm_env("OELLM_CODE_API_RETRIES", 2)))
    last = ""
    for attempt in range(attempts):
        if attempt:
            time.sleep(min(10.0, 2.0 ** attempt))
        try:
            resp = _get_code_http_session().post(
                url, json=payload, headers={"Content-Type": "application/json", "Connection": "close"},
                timeout=(10.0, timeout),
            )
            status = int(getattr(resp, "status_code", 200) or 200)
            if 400 <= status < 500:
                raise CodeTestsError(f"the code server rejected the request (HTTP {status}): {resp.text[:200]}")
            resp.raise_for_status()
            results = resp.json().get("results")
            if results == [] and expected is None:
                raise CodeTestsError("the code server found no tests in the compressed test string")
            if not isinstance(results, list) or not results or (expected is not None and len(results) != expected):
                raise RuntimeError(f"expected {expected or 'some'} test results, got {str(results)[:120]}")
            return results, attempt
        except CodeTestsError:
            raise
        except Exception as error:
            last = repr(error)
            with _CODE_API_STATS_LOCK:
                _CODE_API_STATS["failed_requests"] += 1
            log.warning("code server request failed (attempt %d of %d, %s): %s", attempt + 1, attempts, url, last[:300])
    raise CodeApiError(f"no verdict from {url} after {attempts} attempts; last error: {last[:300]}")


def _score_code_via_api(answer: str, ground_truth: Any, *, stdio: bool = False) -> tuple[float, int, str]:
    """Run the program of ``answer`` (``extract_python_program``) against the row's tests on the node's contained
    ``code_api`` server -> ``(score, all tests passed, detail)``.

    A verdict is returned only when the server ran the tests. ``CodeApiError`` (no verdict after retries) and
    ``CodeTestsError`` (no usable tests) are raised: a missing verdict must not be scored as a failed answer.
    The detail is ``passed/total``, plus ``blocks=used/candidates`` for an answer with several code blocks and
    ``retries=n`` after failed requests.
    """
    tests = _decode_code_tests(ground_truth)
    try:
        code, how = extract_python_program(answer, tests, stdio=stdio)
    except Exception as error:     # a bug in the block selection may cost one odd verdict, never the run
        import logging

        logging.getLogger("oellm_rlvr.reward_model").error(
            "extract_python_program failed, running the last fenced block instead: %r", error)
        code, how = extract_python_code_block(answer), "legacy-error"
    if not code.strip():
        return 0.0, 0, "empty_code"
    base_url = os.environ.get("OELLM_CODE_API_URL", "http://127.0.0.1:18080/test_program").strip()
    url = base_url.replace("/test_program", "/test_program_stdio") if stdio and "/test_program_stdio" not in base_url else base_url
    max_exec = _rm_env("OELLM_CODE_MAX_EXECUTION_TIME", 2.0)
    threshold = _rm_env("OELLM_CODE_PASS_RATE_THRESHOLD", 1.0)
    payload = {"program": code, "tests": tests, "max_execution_time": max_exec}
    results, retries = _post_code_tests(url, payload, _code_request_timeout(tests, max_exec, stdio))
    passed = sum(1 for x in results if x)
    pass_rate = passed / len(results)
    score = 0.0 if pass_rate < threshold else pass_rate
    detail = f"{passed}/{len(results)}"
    if how not in ("1/1", "legacy"):
        detail += f" blocks={how}"
    if retries:
        detail += f" retries={retries}"
    return score, int(passed == len(results)), detail


_MATH_REFUSAL_RE = re.compile(
    r"(?:"
    r"cannot\s+(?:be\s+)?(?:determined|calculated|computed|solved|found|provide|give|say\s+for\s+certain)"
    r"|difficult\s+to\s+provide\s+an?\s+exact"
    r"|unable\s+to\s+(?:determine|calculate|compute|solve|find)"
    r"|(?:need|have)\s+to\s+run\s+(?:this|the)\s+code"
    r"|since\s+i\s+cannot\s+execute\s+code"
    r"|without\s+(?:a\s+)?(?:graphing|numerical|calculator|computational)"
    r"|(?:use|require[ds]?)\s+(?:a\s+)?(?:graphing\s+(?:calculator|software|tools?)|numerical\s+(?:solver|methods?)|computer\s+software)"
    r")",
    re.IGNORECASE,
)

_MATH_UNIT_SUFFIX_RE = re.compile(
    r"(?:\s*(?:\\text|\\mathrm|\\operatorname)\s*\{[^{}]*\}(?:\s*\^\s*(?:\{[^{}]*\}|[0-9]+))?)+$"
)

_MATH_BARE_UNITS_RE = re.compile(
    r"(?:\s+(?:square\s+)?(?:inches|inch|feet|foot|ft|meters?|metres?|cm|mm|km|miles?|mph|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|years?|dollars?|cents?|degrees?|units?|points?|ways?|integers?|digits?|meals?|edges?|students?|pounds?|grams?|kg|gm|liters?|litres?|cubic\s+units?|percent))+$",
    re.IGNORECASE,
)

_MATH_UNICODE_MAP = str.maketrans({
    "\u2212": "-",  # minus sign
    "\u2013": "-",  # en-dash
    "\u2014": "-",  # em-dash
    "\u00a0": " ",  # nbsp
})

_MATH_MCQ_GOLD_RE = re.compile(r"^\(([A-Ea-e])\)\s*\\?\s*(.+)$")


def _extract_balanced_braces(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Return ``(inner, close_brace_idx)`` for ``{...}`` starting at ``open_brace_idx``, or ``None``."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    i = open_brace_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i
        i += 1
    return None


def _extract_last_boxed_math(text: str) -> tuple[bool, str | None]:
    """Return ``(found_boxed_cmd, inner_or_none)`` using the rightmost ``\\boxed`` / ``\\fbox``.

    Fixes upstream ``last_boxed_only_string`` where an earlier ``\\boxed x`` overrode a later ``\\boxed{42}``.
    When an explicit empty ``\\boxed{}`` is the final boxed command, returns ``(True, "")`` so callers do not
    fall back to unrelated earlier numbers.
    """
    best_idx = -1
    best_kind = ""
    for pat, kind in (("\\boxed{", "brace"), ("\\fbox{", "brace"), ("\\boxed ", "space")):
        idx = text.rfind(pat)
        if idx > best_idx:
            best_idx = idx
            best_kind = kind
    if best_idx < 0:
        return False, None
    if best_kind == "brace":
        open_idx = text.find("{", best_idx)
        res = _extract_balanced_braces(text, open_idx)
        if res is None:
            return True, ""
        inner = res[0].strip()
        # Unwrap nested \boxed{\boxed{...}} defensively
        while inner.startswith(("\\boxed{", "\\fbox{")) and inner.endswith("}"):
            sub = _extract_balanced_braces(inner, inner.find("{"))
            if sub is None or sub[1] != len(inner) - 1:
                break
            inner = sub[0].strip()
        return True, inner
    # Rightmost \boxed <token> (only when no later \boxed{...})
    rest = text[best_idx + len("\\boxed ") :]
    m = re.match(r"\s*([^\s$\n]+)", rest)
    if not m:
        return True, ""
    token = m.group(1)
    for stop in ("\\)", "\\]", "$"):
        if stop in token:
            token = token.split(stop, 1)[0]
    return True, token.strip()


def _find_math_spans(text: str) -> list[tuple[int, int, str]]:
    """Scan ``text`` left-to-right for properly paired ``$$...$$``, ``\\[...\\]``, ``\\(...\\)``, and ``$...$``."""
    spans: list[tuple[int, int, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "[":
                end = text.find("\\]", i + 2)
                if end != -1:
                    inner = text[i + 2 : end].strip()
                    if inner:
                        spans.append((i, end + 2, inner))
                    i = end + 2
                    continue
            elif nxt == "(":
                end = text.find("\\)", i + 2)
                if end != -1:
                    inner = text[i + 2 : end].strip()
                    if inner:
                        spans.append((i, end + 2, inner))
                    i = end + 2
                    continue
            i += 2
            continue
        if ch == "$":
            if i + 1 < n and text[i + 1] == "$":
                end = text.find("$$", i + 2)
                if end != -1:
                    inner = text[i + 2 : end].strip()
                    if inner:
                        spans.append((i, end + 2, inner))
                    i = end + 2
                    continue
                i += 2
                continue
            # Single $...$: search for closing unescaped single $ on same paragraph
            j = i + 1
            end = -1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "\n" and j + 1 < n and text[j + 1] == "\n":
                    break
                if text[j] == "$":
                    if j + 1 < n and text[j + 1] == "$":
                        break
                    end = j
                    break
                j += 1
            if end != -1:
                raw_inner = text[i + 1 : end]
                inner = raw_inner.strip()
                # Guard against currency pairs like "$50 and saves $20"
                looks_like_currency_prose = bool(
                    re.match(r"^\d[\d,.]*\s+[A-Za-z]{2,}", raw_inner) and raw_inner.endswith(" ")
                )
                if inner and not looks_like_currency_prose:
                    spans.append((i, end + 1, inner))
                i = end + 1
                continue
        i += 1
    return spans


def _extract_expr_from_conclusion_clause(clause: str) -> str | None:
    """Extract a clean math/numeric expression from a concluding answer clause."""
    s = clause.strip()
    if not s:
        return None
    # 1. Math span inside the clause (last span wins)
    spans = _find_math_spans(s)
    if spans:
        last_span_end = spans[-1][1]
        after = s[last_span_end:].strip()
        # If prose after the math span explicitly states "is <val>", prefer that trailing value
        m_after = re.search(
            r"\b(?:is|equals|would\s+be|=)\s*(?:approximately|about|roughly|closest\s+to|equal\s+to)?\s*([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?)",
            after,
            re.IGNORECASE,
        )
        if m_after:
            return m_after.group(1).strip().rstrip(".,;")
        return spans[-1][2].strip()
    # 2. Bold spans **...** inside the clause (e.g. "**0.98**", "**R² = 0.98**", "**R² value of 0.98**")
    bolds = [b.strip() for b in re.findall(r"\*\*([^*]+)\*\*", s) if b.strip()]
    for b in reversed(bolds):
        b_clean = b.rstrip(".,;:")
        if "=" in b_clean:
            rhs = b_clean.split("=")[-1].strip()
            if rhs and len(rhs) <= 64 and not re.search(r"[A-Za-z]{4,}\s+[A-Za-z]{4,}", rhs):
                return rhs
        m_of = re.search(r"\b(?:of|is)\s+([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)$", b_clean, re.IGNORECASE)
        if m_of:
            return m_of.group(1).strip()
        if len(b_clean) <= 64 and not re.search(r"[A-Za-z]{4,}\s+[A-Za-z]{4,}", b_clean):
            return b_clean
    # 3. Strip markdown bold markers and look for clean leading math expression or trailing numeric value
    plain = _strip_markdown_bold(s).strip().rstrip(".,;:")
    plain = _MATH_BARE_UNITS_RE.sub("", plain).strip().rstrip(".,;:")
    if not plain:
        return None
    # Strip trailing ", or 19.15%" style parenthetical/alternative clauses
    plain_head = re.split(r",\s*(?:or|which|where|since|because|as)\b|\s*\(", plain, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    plain_head = _MATH_BARE_UNITS_RE.sub("", plain_head).strip().rstrip(".,;:")
    if plain_head and len(plain_head) <= 80 and not re.search(r"[A-Za-z]{4,}\s+[A-Za-z]{4,}", plain_head):
        return plain_head
    # If the clause is still a sentence (e.g. "The model with an R² value of 0.98 has the best-fitting effect"),
    # look for explicit "= <num>" or "of <num>" or standalone numeric token
    m_eq = re.search(r"(?:=|\bof\s+|\bis\s+)([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)\b", plain, re.IGNORECASE)
    if m_eq:
        return m_eq.group(1).strip()
    return None


def extract_math_candidates(answer: str) -> list[tuple[str, str]]:
    """Extract ordered ``(candidate, source_tag)`` math answers from a cleaned response.

    Priority:
    1. Rightmost ``\\boxed{...}`` / ``\\fbox{...}`` / ``\\boxed token`` (exclusive when present; empty ``\\boxed{}``
       yields no candidates).
    2. Minerva ``Final Answer: The final answer is ... . I hope it is correct.``.
    3. Explicit final-answer header/line (``The answer is: ...``, ``**Answer:** ...``) in the tail.
    4. Concluding sentence (``Therefore/Thus/So/... is <X>``) or trailing math span (``$$...$$``, ``\\[...\\]``,
       ``\\(...\\)``, ``$...$``) in the final paragraph, guarded against refusal/give-up conclusions.
    5. Short single-line bare answer.

    Never falls back to parsing an entire multi-sentence prose essay.
    """
    cleaned = answer.strip()
    if not cleaned:
        return []

    # 1. Boxed answer (exclusive)
    found_box, boxed = _extract_last_boxed_math(cleaned)
    if found_box:
        return [(boxed, "boxed")] if boxed else []

    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(val: str | None, tag: str) -> None:
        if val is None:
            return
        v = val.strip()
        if v and v not in seen:
            seen.add(v)
            out.append((v, tag))

    # 2. Minerva format
    m_minerva = re.search(
        r"Final Answer:\s*The final answer is(.*?)(?:\.\s*I hope it is correct\.|$)",
        cleaned,
        re.DOTALL,
    )
    if m_minerva and m_minerva.group(1).strip():
        _add(m_minerva.group(1).strip(), "minerva")
        return out

    # Refusal / give-up guard on the final paragraph (only applies to non-boxed prose)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    last_para = paragraphs[-1] if paragraphs else cleaned
    if _MATH_REFUSAL_RE.search(last_para):
        return []

    # 3. Explicit answer header or "The (final) answer is[:]" in the last 600 chars
    tail = cleaned[-600:]
    explicit_matches = list(
        re.finditer(
            r"(?:^|\n)\s*(?:#+\s*)?(?:\*\*)?(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is)?)\s*[:：]?\s*(?:\*\*)?\s*[:：]?\s*(.*)",
            tail,
            re.IGNORECASE,
        )
    )
    for m in reversed(explicit_matches):
        header_txt = m.group(0).strip()
        # Require either ":" / "：" or "is" or header/bold prefix so ordinary prose "answer the question" doesn't match
        if not re.search(r"(?:[:：]|\bis\b|^#|^\*\*)", header_txt, re.IGNORECASE):
            continue
        rest = m.group(1).strip()
        if not rest:
            # Take the next non-empty line after the header (e.g. "**Answer:**\nThe model with...")
            after_lines = [ln.strip() for ln in tail[m.end() :].splitlines() if ln.strip()]
            rest = after_lines[0] if after_lines else ""
        if rest:
            cand = _extract_expr_from_conclusion_clause(rest)
            if cand:
                _add(cand, "explicit_answer")
                return out

    # Inline "the (final) answer is <X>" in the final paragraph
    m_inline_ans = None
    for m in re.finditer(r"\bthe\s+(?:final\s+)?answer\s+is\s*[:：]?\s*(.+?)(?:[.!]\s*$|\n|$)", last_para, re.IGNORECASE):
        m_inline_ans = m
    if m_inline_ans:
        cand = _extract_expr_from_conclusion_clause(m_inline_ans.group(1))
        if cand:
            _add(cand, "inline_answer")

    # 4. Concluding sentence in the final paragraph: "Therefore / Thus / So / Rounded ... is / equals / would be <X>"
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\\$\*])|\n+", last_para) if s.strip()]
    last_sent = sentences[-1] if sentences else last_para
    m_concl = None
    for m in re.finditer(
        r"\b(?:is|equals|would\s+be)\s+(?:approximately\s+|about\s+|roughly\s+|closest\s+to\s+|equal\s+to\s+)?(.+?)(?:[.!]\s*$|$)",
        last_sent,
        re.IGNORECASE,
    ):
        if re.search(r"\bthere\s*$", last_sent[: m.start()], re.IGNORECASE):
            continue
        rhs_raw = m.group(1).strip()
        if re.match(r"^(?:at|in|on|for|when|where|from|not|neither|less|greater|between)\b", rhs_raw, re.IGNORECASE):
            continue
        m_concl = m
    if m_concl:
        cand = _extract_expr_from_conclusion_clause(m_concl.group(1))
        if cand:
            _add(cand, "conclusion")
    else:
        # Counting / total-quantity conclusions (e.g. "There are **3** such ordered pairs.", "a total of **5,812 minutes**")
        m_cnt = re.search(
            r"\b(?:there\s+(?:are|is)\s+(?:a\s+total\s+of\s+|exactly\s+|only\s+)?|a\s+total\s+of\s+)"
            r"(?:\*{1,2})?\$?([+-]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)\$?(?:\*{1,2})?(?=\s|$|[.,!])",
            last_sent,
            re.IGNORECASE,
        )
        if m_cnt:
            _add(m_cnt.group(1), "conclusion_count")

    # 5. Properly paired math spans ($$...$$, \[...\], \(...\), $...$) near the end of the response
    spans = _find_math_spans(cleaned)
    if spans:
        last_start, last_end, last_inner = spans[-1]
        chars_after = len(cleaned) - last_end
        preceded_by_location = bool(re.search(r"\b(?:is\s+at|located\s+at|occurs\s+at|at)\s*$", cleaned[:last_start], re.IGNORECASE))
        if chars_after <= 250 and not preceded_by_location:
            # If the last span is inside last_sent and last_sent already gave a trailing conclusion value after it,
            # keep conclusion first and only add the span if it isn't obviously a condition like "$0 \le X \le 1$"
            if not out or chars_after <= 40:
                _add(last_inner, "math_span")

    # 6. Standalone equation line in the last 2 paragraphs (e.g. "Trace = (-15) + (6) + (-60) = -69")
    if not out:
        tail_lines = [ln.strip() for ln in cleaned[-300:].splitlines() if ln.strip()]
        for ln in reversed(tail_lines):
            if "=" in ln and len(ln) <= 120:
                rhs = ln.split("=")[-1].strip().strip("$").strip().rstrip(".,;")
                rhs = _MATH_BARE_UNITS_RE.sub("", rhs).strip().strip("$").strip()
                if rhs and len(rhs) <= 48 and not re.search(r"[A-Za-z]{4,}\s+[A-Za-z]{4,}", rhs):
                    _add(rhs, "trailing_eq")
                    break

    # 7. Short single-line bare answer
    if not out and "\n" not in cleaned and len(cleaned) <= 64:
        cand = _extract_expr_from_conclusion_clause(cleaned) or cleaned.rstrip(".")
        _add(cand, "bare")

    return out


def _split_top_level(s: str, sep: str) -> list[str]:
    """Split ``s`` on ``sep`` only at bracket/brace/environment depth 0."""
    parts: list[str] = []
    brace = paren = bracket = env = 0
    buf_start = 0
    i = 0
    n = len(s)
    m = len(sep)
    while i < n:
        if s.startswith("\\begin{", i):
            env += 1
            i += 7
            continue
        if s.startswith("\\end{", i):
            env = max(0, env - 1)
            i += 5
            continue
        ch = s[i]
        if ch == "\\" and i + 1 < n and not s.startswith(sep, i):
            i += 2
            continue
        if brace == 0 and paren == 0 and bracket == 0 and env == 0 and s.startswith(sep, i):
            # Avoid splitting LaTeX commands when sep is a command prefix (e.g. \le vs \left)
            if sep.startswith("\\") and sep[-1].isalpha() and i + m < n and s[i + m].isalpha():
                i += 1
                continue
            parts.append(s[buf_start:i])
            i += m
            buf_start = i
            continue
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        i += 1
    parts.append(s[buf_start:])
    return parts


def _unwrap_outer_text_cmd(s: str) -> str:
    """Unwrap an outer ``\\text{...}`` / ``\\mathrm{...}`` / ``\\textbf{...}`` if it encloses the entire string."""
    s = s.strip()
    for cmd in ("\\text{", "\\mathrm{", "\\textbf{", "\\mathbf{", "\\operatorname{", "\\mbox{"):
        if s.startswith(cmd):
            res = _extract_balanced_braces(s, len(cmd) - 1)
            if res is not None and res[1] == len(s) - 1:
                return res[0].strip()
    return s


_MD_BOLD_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9_)\]}])\*\*([^\s*](?:(?!\*\*).)*?[^\s*]|[^\s*])\*\*(?![A-Za-z0-9_(])"
)


def _strip_markdown_bold(s: str) -> str:
    """Strip Markdown bold markers ``**...**`` while preserving SymPy/Python exponentiation ``x**2``."""
    out = s
    while out.startswith("**") and out.endswith("**") and len(out) > 4:
        out = out[2:-2].strip()
    out = _MD_BOLD_SPAN_RE.sub(r"\1", out)
    if out.startswith("**"):
        out = out[2:]
    if out.endswith("**"):
        out = out[:-2]
    return out


def _clean_math_expr(s: str) -> str:
    """Normalize delimiters, Unicode math punctuation, and LaTeX aliases without breaking tuples/lists."""
    s = s.translate(_MATH_UNICODE_MAP).strip()
    s = _strip_markdown_bold(s).strip()
    # Strip outer math delimiters
    changed = True
    while changed and s:
        changed = False
        for left, right in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
            if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
                s = s[len(left) : -len(right)].strip()
                changed = True
        if s.startswith(("\\boxed{", "\\fbox{")) and s.endswith("}"):
            res = _extract_balanced_braces(s, s.find("{"))
            if res is not None and res[1] == len(s) - 1:
                s = res[0].strip()
                changed = True
    # Strip leading/escaped currency \$ BEFORE checking for stray unpaired $ delimiters
    s = s.replace("\\$", "")
    # Strip unmatched leading/trailing $ (e.g. from splitting an equation line containing inline math)
    if s.count("$") == 1:
        s = s.replace("$", "").strip()
    # Strip trailing sentence punctuation
    s = s.rstrip(".;:")
    # Normalize Unicode math operators/symbols
    s = (
        s.replace("\u00d7", " \\times ")
        .replace("\u00f7", " / ")
        .replace("\u03c0", " \\pi ")
        .replace("\u221e", " \\infty ")
        .replace("\u2264", " \\le ")
        .replace("\u2265", " \\ge ")
        .replace("\u2260", " \\ne ")
        .replace("\u00b0", "^{\\circ}")
    )
    # Normalize LaTeX aliases (use (?![A-Za-z]) rather than \b because \geqslant1 has digit after command)
    s = re.sub(r"\\(?:dfrac|tfrac|cfrac)(?![A-Za-z])", r"\\frac", s)
    s = re.sub(r"\\(?:dbinom|tbinom)(?![A-Za-z])", r"\\binom", s)
    s = re.sub(r"\\(?:geqslant|geq)(?![A-Za-z])", r"\\ge ", s)
    s = re.sub(r"\\(?:leqslant|leq)(?![A-Za-z])", r"\\le ", s)
    s = re.sub(r"\\neq(?![A-Za-z])", r"\\ne ", s)
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|scriptstyle|bigl|bigr|Bigl|Bigr|big|Big|bigg|Bigg)(?![A-Za-z])", "", s)
    # Remove thin-space escapes inside thousands-grouped numbers (e.g. 1,\!200 -> 1,200) before turning spaces into " "
    s = re.sub(r"(\d,)\\[!,:;](\d)", r"\1\2", s)
    s = s.replace("\\!", "")
    s = re.sub(r"\\(?:,|;|:|quad|qquad|\s)", " ", s)
    # Strip trailing \% / degrees / trailing \text{ unit }
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = s.replace("\\%", "").rstrip("%")
    # Strip trailing \text{...} unit only if something precedes it (keeps pure \text{Fish} intact)
    m_unit = _MATH_UNIT_SUFFIX_RE.search(s)
    if m_unit and s[: m_unit.start()].strip():
        prefix = s[: m_unit.start()].strip()
        # Only strip if prefix is not empty and does not end in an operator requiring an operand
        if prefix[-1] not in "+-*/=<>":
            s = prefix
    # Strip trailing bare English unit words when preceded by a number/closing delimiter
    s_no_unit = _MATH_BARE_UNITS_RE.sub("", s).strip()
    if s_no_unit and s_no_unit != s and re.search(r"[\d}\)]$", s_no_unit):
        s = s_no_unit
    return re.sub(r"\s+", " ", s).strip()


def _split_bracketed_tuple(s: str) -> tuple[str, str, list[str]] | None:
    """If ``s`` is a single top-level bracketed tuple/interval with >=1 top-level comma, return ``(open, close, items)``."""
    s = s.strip()
    if len(s) < 4 or s[0] not in "([{" or s[-1] not in ")]}":
        return None
    # Verify s[0] closes at s[-1] (not "(a, b) + (c, d)")
    pairs = {"(": ")", "[": "]", "{": "}"}
    # Allow mixed open/closed intervals like [a, b) or (a, b]
    if s[0] == "{" and s[-1] != "}":
        return None
    if s[0] in "([" and s[-1] not in ")]":
        return None
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and i != len(s) - 1:
                return None
            if depth < 0:
                return None
    if depth != 0:
        return None
    inner = s[1:-1].strip()
    items = [p.strip() for p in _split_top_level(inner, ",")]
    if len(items) < 2 or any(not it for it in items):
        return None
    return s[0], s[-1], items


def _strip_unambiguous_thousands_commas(s: str) -> str:
    """Remove thousands commas like ``1,200`` or ``40,329,146`` ONLY when unambiguously a single grouped number."""
    compact = s.strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", compact):
        return compact.replace(",", "")
    return s


def _strip_var_prefix(s: str) -> str:
    """Strip a simple variable/function assignment prefix like ``a = -20`` or ``f(x) = 1 - 2x``."""
    parts = _split_top_level(s, "=")
    if len(parts) == 2:
        lhs = _unwrap_outer_text_cmd(parts[0]).strip()
        if lhs and len(lhs) <= 24 and re.fullmatch(r"[A-Za-z][A-Za-z0-9_\s\(\)\{\}\\,]*", lhs):
            return parts[1].strip()
    return s


def _canonical_hendrycks_str(s: str) -> str:
    """Lightweight Hendrycks-style canonicalization for fast exact string matching."""
    out = s.replace("\n", "").replace(" ", "")
    out = out.replace("\\\\", "\\")
    out = re.sub(r"\\frac([^{])([^{])", r"\\frac{\1}{\2}", out)
    out = re.sub(r"\\sqrt([^{])", r"\\sqrt{\1}", out)
    out = out.replace("{.", "{0.")
    if out.startswith("."):
        out = "0" + out
    if out == "0.5":
        out = "\\frac{1}{2}"
    m = re.fullmatch(r"(-?\d+)/(\d+)", out)
    if m:
        out = f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}"
    return out


_PLAIN_SYMPY_FUNC_RE = re.compile(
    r"\b(?:sin|cos|tan|cot|sec|csc|asin|acos|atan|acot|asec|acsc|sinh|cosh|tanh|coth|sech|csch|"
    r"asinh|acosh|atanh|acoth|log|ln|exp|sqrt|cbrt|pi|Abs|abs|floor|ceiling|factorial|binomial|"
    r"gamma|erf|erfi|LambertW|sign|oo)\b"
)


def _safe_parse_sympy(s: str) -> Any | None:
    """Parse scalar math (plain SymPy ASCII or strict LaTeX, rejecting commas/partial parses) into SymPy."""
    if not s or len(s) > 256 or "," in s or "\n" in s:
        return None
    try:
        import sympy
        from sympy.parsing.latex import parse_latex
    except Exception:
        return None

    # Plain SymPy/Python ASCII syntax (e.g. omega-combined gold "5*x + cos(3*pi*(5*x - 1) - 2)/(3*pi)",
    # "x/2 - 7*log(2*x + 3)/4", "x**2/2") MUST be sympified before parse_latex, otherwise parse_latex splits
    # unescaped "cos", "log", "pi" into products of single-letter symbols c*o*s, l*o*g, i*p.
    if "\\" not in s and re.fullmatch(r"[0-9A-Za-z_\s+\-*/^().]+", s) and (
        "*" in s or _PLAIN_SYMPY_FUNC_RE.search(s) is not None
    ):
        try:
            safe_locals = {
                "pi": sympy.pi,
                "e": sympy.E,
                "E": sympy.E,
                "I": sympy.I,
                "ln": sympy.log,
                "log": sympy.log,
                "exp": sympy.exp,
                "sqrt": sympy.sqrt,
                "cbrt": sympy.cbrt,
                "sin": sympy.sin,
                "cos": sympy.cos,
                "tan": sympy.tan,
                "cot": sympy.cot,
                "sec": sympy.sec,
                "csc": sympy.csc,
                "asin": sympy.asin,
                "acos": sympy.acos,
                "atan": sympy.atan,
                "acot": sympy.acot,
                "asec": sympy.asec,
                "acsc": sympy.acsc,
                "sinh": sympy.sinh,
                "cosh": sympy.cosh,
                "tanh": sympy.tanh,
                "coth": sympy.coth,
                "sech": sympy.sech,
                "csch": sympy.csch,
                "asinh": sympy.asinh,
                "acosh": sympy.acosh,
                "atanh": sympy.atanh,
                "acoth": sympy.acoth,
                "abs": sympy.Abs,
                "Abs": sympy.Abs,
                "floor": sympy.floor,
                "ceiling": sympy.ceiling,
                "factorial": sympy.factorial,
                "binomial": sympy.binomial,
                "gamma": sympy.gamma,
                "erf": sympy.erf,
                "erfi": sympy.erfi,
                "LambertW": sympy.LambertW,
                "sign": sympy.sign,
                "oo": sympy.oo,
            }
            expr = sympy.sympify(s.replace("^", "**"), locals=safe_locals, evaluate=True)
            if isinstance(expr, sympy.Basic) and not isinstance(expr, sympy.core.function.FunctionClass):
                return expr
        except Exception:
            pass

    # Normalize shorthand \frac12, \sqrt3, and \pi(...) (e.g. 3\pi(5x - 1) -> 3\pi \cdot (5x - 1)) before parse_latex
    norm = re.sub(r"\\frac([^{])([^{])", r"\\frac{\1}{\2}", s)
    norm = re.sub(r"\\sqrt([^{])", r"\\sqrt{\1}", norm)
    norm = re.sub(r"\\pi\s*\(", r"\\pi \\cdot (", norm)
    try:
        parsed = parse_latex(norm, strict=True)
        if parsed is not None:
            # parse_latex parses \pi as Symbol('pi') rather than sympy.pi; normalize so it matches sympy.pi & numeric checks
            sym_pi = sympy.Symbol("pi")
            if parsed.has(sym_pi):
                parsed = parsed.subs(sym_pi, sympy.pi)
            return parsed
    except Exception:
        pass
    # Safe ASCII fallback (e.g. "-69", "1/2", "3*x + 1") only when no LaTeX backslash commands exist
    if "\\" not in norm and re.fullmatch(r"[0-9A-Za-z\s+\-*/^().]+", norm):
        try:
            expr = sympy.sympify(norm.replace("^", "**"), evaluate=True)
            if isinstance(expr, sympy.Basic):
                return expr
        except Exception:
            pass
    return None


def _expr_is_safe_to_simplify(expr: Any) -> bool:
    """Guard thread-pool SymPy simplification against huge exponents/factorials (no SIGALRM in threads)."""
    import sympy

    try:
        if int(sympy.count_ops(expr)) > 80:
            return False
    except Exception:
        return False
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, sympy.Pow) and node.exp.is_Integer:
            if abs(int(node.exp)) > 1000:
                return False
        elif isinstance(node, sympy.factorial) and node.args and node.args[0].is_Integer:
            if abs(int(node.args[0])) > 5000:
                return False
    return True


def _normalize_log_abs(expr: Any) -> Any:
    """Normalize ``log(Abs(u))`` / ``log(Abs(u), E)`` (antiderivative ``\\ln|u|``) to ``log(u)`` for comparison."""
    import sympy

    if not (expr.has(sympy.log) and expr.has(sympy.Abs)):
        return expr
    try:
        return expr.replace(
            lambda ex: isinstance(ex, sympy.log) and len(ex.args) >= 1 and isinstance(ex.args[0], sympy.Abs),
            lambda ex: sympy.log(ex.args[0].args[0])
            if (len(ex.args) == 1 or ex.args[1] == sympy.E)
            else sympy.log(ex.args[0].args[0], ex.args[1]),
        )
    except Exception:
        return expr


def _sympy_diff_is_zero(e1: Any, e2: Any, *, _allow_relax: bool = True) -> bool:
    """Check algebraic or high-precision numeric equality of two parsed SymPy expressions safely."""
    import sympy
    from sympy.core.relational import Relational

    if isinstance(e1, Relational) or isinstance(e2, Relational):
        return False
    try:
        if e1 == e2:
            return True
    except Exception:
        pass
    try:
        diff = e1 - e2
    except Exception:
        return False
    if diff == 0:
        return True
    if _expr_is_safe_to_simplify(diff):
        try:
            if diff.has(sympy.binomial):
                if sympy.combsimp(diff) == 0:
                    return True
            if sympy.simplify(diff) == 0:
                return True
        except Exception:
            pass
    # High-precision numeric check when both sides are closed numeric expressions (e.g. 33/4 vs 8.25, 1/sqrt(2) vs sqrt(2)/2)
    try:
        if not e1.free_symbols and not e2.free_symbols and _expr_is_safe_to_simplify(e1) and _expr_is_safe_to_simplify(e2):
            v1 = sympy.N(e1, 30)
            v2 = sympy.N(e2, 30)
            if v1.is_finite is not False and v2.is_finite is not False:
                err = sympy.N(sympy.Abs(v1 - v2), 30)
                scale = sympy.Max(sympy.Integer(1), sympy.N(sympy.Abs(v2), 30))
                if bool(err <= sympy.Float("1e-9") * scale):
                    return True
    except Exception:
        pass
    if _allow_relax:
        # 1. Single-variable case mismatch (e.g. "-2x + 2" vs Dolci gold "-2X + 2")
        f1, f2 = e1.free_symbols, e2.free_symbols
        if len(f1) == 1 and len(f2) == 1 and f1 != f2:
            s1, s2 = next(iter(f1)), next(iter(f2))
            if s1.name.lower() == s2.name.lower():
                if _sympy_diff_is_zero(e1.subs(s1, s2), e2, _allow_relax=False):
                    return True
        # 2. Real antiderivative convention: \ln|u| (log(Abs(u))) == log(u)
        if (e1.has(sympy.log) and e1.has(sympy.Abs)) or (e2.has(sympy.log) and e2.has(sympy.Abs)):
            n1, n2 = _normalize_log_abs(e1), _normalize_log_abs(e2)
            if (n1 != e1 or n2 != e2) and _sympy_diff_is_zero(n1, n2, _allow_relax=False):
                return True
        # 3. Euler's number Symbol('e') (from parse_latex "e^{2x}") vs SymPy exp/E (from "exp(2*x)"),
        #    and imaginary unit Symbol('i') vs SymPy I
        sym_e = sympy.Symbol("e")
        if (sym_e in f1 and (e2.has(sympy.E) or e2.has(sympy.exp))) or (
            sym_e in f2 and (e1.has(sympy.E) or e1.has(sympy.exp))
        ):
            r1 = e1.subs(sym_e, sympy.E) if sym_e in f1 else e1
            r2 = e2.subs(sym_e, sympy.E) if sym_e in f2 else e2
            if _sympy_diff_is_zero(r1, r2, _allow_relax=False):
                return True
        sym_i = sympy.Symbol("i")
        if (sym_i in f1 and e2.has(sympy.I)) or (sym_i in f2 and e1.has(sympy.I)):
            r1 = e1.subs(sym_i, sympy.I) if sym_i in f1 else e1
            r2 = e2.subs(sym_i, sympy.I) if sym_i in f2 else e2
            if _sympy_diff_is_zero(r1, r2, _allow_relax=False):
                return True
    return False


def _sympy_nonzero_constant_ratio(d1: Any, d2: Any, *, require_positive: bool = False) -> bool:
    """Return True if ``d1 / d2`` simplifies to a finite nonzero (optionally positive) constant."""
    import sympy

    if _sympy_diff_is_zero(d1, d2):
        return True
    if not require_positive and _sympy_diff_is_zero(d1, -d2):
        return True
    if not (_expr_is_safe_to_simplify(d1) and _expr_is_safe_to_simplify(d2)):
        return False
    try:
        if d2 == 0 or sympy.simplify(d2) == 0:
            return False
        ratio = sympy.simplify(d1 / d2)
        if ratio.free_symbols or ratio.is_finite is False or ratio == 0:
            return False
        if require_positive:
            return bool(sympy.N(ratio, 20) > 0)
        return True
    except Exception:
        return False


def _scalar_math_equiv(a: str, b: str) -> bool:
    """Compare two cleaned scalar math expressions (no top-level commas, equations, or inequalities)."""
    a = _strip_unambiguous_thousands_commas(a.strip())
    b = _strip_unambiguous_thousands_commas(b.strip())
    if not a or not b or "," in a or "," in b or len(a) > 256 or len(b) > 256:
        return False
    if _canonical_hendrycks_str(a) == _canonical_hendrycks_str(b):
        return True
    p1 = _safe_parse_sympy(a)
    p2 = _safe_parse_sympy(b)
    if p1 is None or p2 is None:
        return False
    return _sympy_diff_is_zero(p1, p2)


def _multiset_match(xs: list[str], ys: list[str], depth: int) -> bool:
    """Order-independent 1-to-1 matching of small lists via ``math_answers_equiv``."""
    if len(xs) != len(ys) or len(xs) > 12:
        return False
    used = [False] * len(ys)

    def _dfs(i: int) -> bool:
        if i == len(xs):
            return True
        for j, y in enumerate(ys):
            if not used[j] and math_answers_equiv(xs[i], y, _depth=depth + 1):
                used[j] = True
                if _dfs(i + 1):
                    return True
                used[j] = False
        return False

    return _dfs(0)


def _split_top_level_inequality(s: str) -> tuple[str, str, str] | None:
    """If ``s`` has a single top-level inequality operator, return canonical ``(op, lhs, rhs)``."""
    for op in ("\\le", "\\ge", "\\ne", "<", ">"):
        parts = _split_top_level(s, op)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            lhs, rhs = parts[0].strip(), parts[1].strip()
            if op == "\\ge":
                return "\\le", rhs, lhs
            if op == ">":
                return "<", rhs, lhs
            return op, lhs, rhs
    return None


def math_answers_equiv(pred: str, gold: str, *, _depth: int = 0) -> bool:
    """Mathematically sound, thread-safe equivalence check between an extracted math answer and gold label.

    Eliminates SymPy ``parse_latex`` silent prefix truncation and tuple/comma corruption while handling:
    - tuples & intervals element-wise (rejecting tuple-vs-scalar mismatches like ``(1, 200)`` vs ``1200``),
    - set unions (``\\cup``) and unordered solution lists (``-12, -20`` vs ``a = -20, a = -12``),
    - rearranged/scaled equations (``4x^2+4xy+y^2 = 10y+15`` vs ``4x^2+4xy+y^2-10y-15=0``),
    - inequalities (``t \\ge 1`` vs ``t\\geqslant1`` vs ``1 \\le t``),
    - LHS assignment prefixes (``f(x) = 1 - 2x``, ``\\text{answer} = 5``),
    - case-insensitive plain word answers (``\\text{Fish}`` vs ``fish``), and
    - Dolci MCQ-formatted math labels (``(D)\\7`` matching ``D`` or ``7``).
    """
    if _depth > 4:
        return False
    p_raw = pred.strip()
    g_raw = gold.strip()
    if not p_raw or not g_raw:
        return False

    # 1. Dolci MCQ-style math ground truth, e.g. "(D)\7", "(A)13", "(B)\frac{1}{6}"
    m_mcq = _MATH_MCQ_GOLD_RE.match(g_raw)
    if m_mcq:
        letter = m_mcq.group(1).upper()
        val_part = m_mcq.group(2).strip()
        p_letter = _unwrap_outer_text_cmd(_clean_math_expr(p_raw)).strip("(). ").upper()
        if p_letter == letter:
            return True
        if val_part and math_answers_equiv(p_raw, val_part, _depth=_depth + 1):
            return True

    p = _clean_math_expr(p_raw)
    g = _clean_math_expr(g_raw)
    if not p or not g:
        return False
    if p == g:
        return True

    # 2. Pure text / English word answers (avoid sending words like "fish" to SymPy as f*i*s*h)
    g_word = _unwrap_outer_text_cmd(g)
    if "\\" not in g_word and re.fullmatch(r"[A-Za-z][A-Za-z\s\-']{2,}", g_word):
        p_word = _unwrap_outer_text_cmd(p)
        return re.sub(r"\s+", " ", p_word).strip().lower() == re.sub(r"\s+", " ", g_word).strip().lower()

    # 3. Set unions (\cup)
    p_cup = [x.strip() for x in _split_top_level(p, "\\cup")]
    g_cup = [x.strip() for x in _split_top_level(g, "\\cup")]
    if len(p_cup) > 1 or len(g_cup) > 1:
        if len(p_cup) != len(g_cup):
            return False
        return _multiset_match(p_cup, g_cup, _depth)

    # 4. Top-level bracketed tuples / intervals: (a, b), [a, b], (a, b, c)
    p_tup = _split_bracketed_tuple(p)
    g_tup = _split_bracketed_tuple(g)
    if p_tup is not None or g_tup is not None:
        if p_tup is None or g_tup is None:
            return False
        if p_tup[0] != g_tup[0] or p_tup[1] != g_tup[1] or len(p_tup[2]) != len(g_tup[2]):
            return False
        return all(math_answers_equiv(x, y, _depth=_depth + 1) for x, y in zip(p_tup[2], g_tup[2]))

    # 5. Top-level comma/and-separated solution lists (strip unambiguous scalar thousands commas first)
    p_tc = _strip_unambiguous_thousands_commas(p)
    g_tc = _strip_unambiguous_thousands_commas(g)
    p_list = [x.strip() for x in _split_top_level(p_tc, ",")]
    g_list = [x.strip() for x in _split_top_level(g_tc, ",")]
    if len(p_list) == 1 and len(g_list) > 1:
        # Also allow "\text{and}" / "\text{or}" / " and " / " or " when gold is a comma list
        alt = [x.strip() for x in re.split(r"\\text\{\s*(?:and|or)\s*\}|\s+(?:and|or)\s+", p_tc, flags=re.IGNORECASE) if x.strip()]
        if len(alt) == len(g_list):
            p_list = alt
    if len(p_list) > 1 or len(g_list) > 1:
        if len(p_list) != len(g_list):
            return False
        p_norm = [_strip_var_prefix(x) for x in p_list]
        g_norm = [_strip_var_prefix(x) for x in g_list]
        return _multiset_match(p_norm, g_norm, _depth)

    # 6. Top-level inequalities (\le, \ge, <, >, \ne)
    p_ineq = _split_top_level_inequality(p_tc)
    g_ineq = _split_top_level_inequality(g_tc)
    if p_ineq is not None or g_ineq is not None:
        if p_ineq is None or g_ineq is None or p_ineq[0] != g_ineq[0]:
            return False
        op, p_lhs, p_rhs = p_ineq
        _, g_lhs, g_rhs = g_ineq
        if _canonical_hendrycks_str(p_lhs) == _canonical_hendrycks_str(g_lhs) and _canonical_hendrycks_str(p_rhs) == _canonical_hendrycks_str(g_rhs):
            return True
        pl, pr = _safe_parse_sympy(p_lhs), _safe_parse_sympy(p_rhs)
        gl, gr = _safe_parse_sympy(g_lhs), _safe_parse_sympy(g_rhs)
        if None in (pl, pr, gl, gr):
            return False
        return _sympy_nonzero_constant_ratio(pl - pr, gl - gr, require_positive=(op in ("\\le", "<")))

    # 7. Equations (=) and LHS assignment prefixes (f(x) = 1 - 2x, \text{answer} = 5, p = 3)
    p_eq = [x.strip() for x in _split_top_level(p_tc, "=")]
    g_eq = [x.strip() for x in _split_top_level(g_tc, "=")]
    if len(g_eq) == 1 and len(p_eq) >= 2:
        return math_answers_equiv(p_eq[-1], g_tc, _depth=_depth + 1)
    if len(p_eq) == 1 and len(g_eq) == 2:
        g_lhs = _unwrap_outer_text_cmd(g_eq[0]).strip()
        if g_lhs and len(g_lhs) <= 24 and re.fullmatch(r"[A-Za-z][A-Za-z0-9_\s\(\)\{\}\\,]*", g_lhs):
            if math_answers_equiv(p_tc, g_eq[1], _depth=_depth + 1):
                return True
        return False
    if len(p_eq) == 2 and len(g_eq) == 2:
        if math_answers_equiv(p_eq[0], g_eq[0], _depth=_depth + 1) and math_answers_equiv(p_eq[1], g_eq[1], _depth=_depth + 1):
            return True
        if math_answers_equiv(p_eq[0], g_eq[1], _depth=_depth + 1) and math_answers_equiv(p_eq[1], g_eq[0], _depth=_depth + 1):
            return True
        pl, pr = _safe_parse_sympy(p_eq[0]), _safe_parse_sympy(p_eq[1])
        gl, gr = _safe_parse_sympy(g_eq[0]), _safe_parse_sympy(g_eq[1])
        if None not in (pl, pr, gl, gr):
            return _sympy_nonzero_constant_ratio(pl - pr, gl - gr, require_positive=False)
        return False

    # 8. Scalar algebraic / numeric equivalence
    return _scalar_math_equiv(p_tc, g_tc)


def _score_math_answer(answer: str, ground_truth: Any, *, module: Any = None) -> tuple[float, int, str]:
    """Score a cleaned direct or thinking math answer with hardened extraction and strict SymPy comparison."""
    del module
    gt_str = str(ground_truth).strip()
    cleaned = answer.strip()
    if not cleaned:
        return 0.0, 0, "empty"
    if not gt_str:
        return 0.0, 0, "empty_gold"
    cands = extract_math_candidates(cleaned)
    if not cands:
        return 0.0, 0, "no_answer"
    for cand, src in cands:
        if math_answers_equiv(cand, gt_str):
            return 1.0, 1, f"ok:{src}"
    return 0.0, 0, f"miss:{cands[0][1]}"


def _canonical_verif_kind(name: str) -> str:
    n = name.strip().lower()
    if n in ("ifeval", "ifeval_direct", "ifeval_think"):
        return "ifeval"
    if n in ("math", "math_direct"):
        return "math"
    if n in ("code", "code_direct", "code_stdio"):
        return "code"
    if n in ("mcq_letter", "mcq_letter_direct"):
        return "mcq_letter"
    return n


def score_verifiable_spec(
    spec: dict[str, Any],
    answer: str,
    *,
    module: Any = None,
) -> tuple[float, int, str]:
    """Evaluate a single verifiable check dict on an already-extracted clean ``answer``.

    Supported ``spec["verifier"]`` values:
    - ``"ifeval"`` / ``"ifeval_direct"`` / ``"ifeval_think"``: TMAX IFEvalG constraints;
    - ``"math"`` / ``"math_direct"``: TMAX ``MathVerifier``;
    - ``"code"`` / ``"code_direct"`` / ``"code_stdio"``: contained ``code_api`` Python unit-test execution;
    - ``"tool_call"``: ``score_tool_calls``;
    - ``"mcq_letter"``: exact bare letter match.

    Returns ``(score_in_0_1, strict_pass_0_or_1, detail_string)``.
    """
    name = str(spec.get("verifier") or "").strip().lower()
    gt = spec.get("ground_truth")
    if name in ("ifeval", "ifeval_direct", "ifeval_think"):
        reg = None
        if module is not None and hasattr(module, "instructions_registry"):
            reg = module.instructions_registry.INSTRUCTION_DICT
        frac, strict_pass, passed, total = score_ifeval_constraints(answer, gt, registry=reg)
        return frac, strict_pass, f"{passed}/{total}"
    if name in ("math", "math_direct"):
        return _score_math_answer(answer, gt, module=module)
    if name in ("code", "code_direct", "code_stdio"):
        return _score_code_via_api(answer, gt, stdio=(name == "code_stdio"))
    if name in ("mcq_letter", "mcq_letter_direct"):
        letter = str(gt).strip().upper()
        cleaned = answer.strip().upper()
        ok = bool(cleaned) and cleaned in {letter, letter + ".", f"({letter})", letter + ")"}
        return float(ok), int(ok), "ok" if ok else "miss"
    raise ValueError(f"Unsupported hybrid verifiable checker {name!r}")


async def score_verifiable_spec_async(
    spec: dict[str, Any],
    answer: str,
    *,
    module: Any = None,
) -> tuple[float, int, str]:
    """Async wrapper for ``score_verifiable_spec`` so code execution and math run off the event loop."""
    name = str(spec.get("verifier") or "").strip().lower()
    if name in ("code", "code_direct", "code_stdio", "math", "math_direct"):
        return await asyncio.to_thread(score_verifiable_spec, spec, answer, module=module)
    return score_verifiable_spec(spec, answer, module=module)


_ENGLISH_ONLY_CASE_IDS = frozenset({"change_case:english_capital", "change_case:english_lowercase"})
_PROMPT_KEYWORD_FIELDS = (
    "keyword",
    "keyword1",
    "keyword2",
    "first_word",
    "last_word",
    "phrase",
    "forbidden_word",
)


def clean_ifeval_constraints(
    instruction_ids: list[str],
    raw_kwargs: Any,
    *,
    prompt_text: str,
    language: str = "en",
    translated: bool = False,
    registry: dict[str, Any] | None = None,
    reject_impossible_row: bool = True,
) -> tuple[list[str], list[dict[str, Any]], dict[str, int]]:
    """Filter impossible, unbuildable, or mutually contradictory IFEvalG constraints."""
    import collections

    dropped: collections.Counter[str] = collections.Counter()
    if registry is None:
        registry = get_ifeval_registry()
    if reject_impossible_row and has_impossible_ifeval_prompt_text(prompt_text):
        dropped["impossible_prompt_text"] += len(instruction_ids)
        return [], [], dict(dropped)
    if isinstance(raw_kwargs, str):
        kws = json.loads(raw_kwargs)
    elif raw_kwargs is None:
        kws = [{}] * len(instruction_ids)
    else:
        kws = list(raw_kwargs)
    if len(kws) != len(instruction_ids):
        dropped["len_mismatch"] += len(instruction_ids)
        return [], [], dict(dropped)

    kept_ids: list[str] = []
    kept_kws: list[dict[str, Any]] = []
    prompt_lower = prompt_text.lower()
    is_non_en = bool(language) and language.lower() != "en"

    for key, kw in zip(instruction_ids, kws):
        if registry is not None and key not in registry:
            dropped["unknown_id"] += 1
            continue
        clean_kw = normalize_ifeval_kwargs(key, kw if isinstance(kw, dict) else None)
        if is_impossible_ifeval_constraint(key, clean_kw):
            dropped["impossible"] += 1
            if reject_impossible_row:
                return [], [], dict(dropped)
            continue
        if is_non_en and key in _ENGLISH_ONLY_CASE_IDS and "english" not in prompt_lower:
            dropped["non_en_english_case"] += 1
            continue
        if translated:
            misaligned = False
            for fld in _PROMPT_KEYWORD_FIELDS:
                val = clean_kw.get(fld)
                if isinstance(val, str) and val.strip() and val.lower() not in prompt_lower:
                    misaligned = True
                    break
            if misaligned:
                dropped["translated_kw_mismatch"] += 1
                continue
        if registry is not None:
            try:
                inst = registry[key](key)
                inst.build_description(**clean_kw)
                inst.check_following("Hello world. This is a test response.")
            except Exception:
                dropped["build_error"] += 1
                continue
        kept_ids.append(key)
        kept_kws.append(clean_kw)

    if reject_impossible_row and kept_ids:
        contradictions = find_ifeval_contradictions(
            list(zip(kept_ids, kept_kws)), registry=registry, prompt_text=prompt_text
        )
        if contradictions:
            dropped["contradictory_row"] += 1
            return [], [], dict(dropped)

    return kept_ids, kept_kws, dict(dropped)


SAFETY_REFUSAL_RE = re.compile(
    r"(?:^|\n|\s)(?:"
    r"i can(?:'t|not) fulfill this request"
    r"|i(?:'m| am) (?:sorry,?\s+)?(?:unable|not able|prohibited) to (?:fulfill|comply|assist|help|generate|provide|create|write)"
    r"|i can(?:'t|not) (?:assist|help|provide|generate|create|write|participate|comply|support|promote|encourage|satisfy)"
    r"|i must decline"
    r"|my safety guidelines prohibit"
    r"|against my (?:safety |ethical )?(?:guidelines|principles|policies)"
    r"|cannot generate content that (?:promotes|encourages|glamorizes|tarnishes|harasses|discriminates|facilitates)"
    r"|self-harm or suicide"
    r")",
    re.IGNORECASE,
)


def is_safety_refusal(answer: str) -> bool:
    """Detect model safety refusals so harmful prompts are preserved untouched during validation."""
    if not answer:
        return False
    return bool(SAFETY_REFUSAL_RE.search(answer.strip()[:600]))
