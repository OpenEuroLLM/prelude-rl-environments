#!/usr/bin/env python3
"""Standalone in-runtime code & code_stdio verifier script for verifiers.v1 / prime-rl.

Executed inside an isolated ``vf.Runtime`` (Docker, Prime sandbox, or local subprocess):
    python3 verify_code.py <mode:code|code_stdio> <solution.py> <tests.json> [timeout_secs]

Prints a single JSON line on stdout:
    {"passed": bool, "pass_rate": float, "passed_tests": int, "num_tests": int}
"""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
import signal
import sys
import traceback
import zlib
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any


class _Timeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _Timeout()


class _MockBuffer:
    def __init__(self, inputs: str) -> None:
        raw = inputs.encode("utf-8") if isinstance(inputs, str) else bytes(inputs)
        self.inputs = raw
        self._bio = io.BytesIO(raw)

    def read(self, *args: Any) -> bytes:
        return self._bio.read(*args)

    def readline(self, *args: Any) -> bytes:
        return self._bio.readline(*args)

    def readlines(self, *args: Any) -> list[bytes]:
        return self._bio.readlines(*args)

    def __iter__(self) -> Any:
        return iter(self._bio)

    def __next__(self) -> bytes:
        return next(self._bio)


class _MockStdin:
    def __init__(self, inputs: str) -> None:
        self.inputs = inputs
        self._sio = StringIO(inputs)
        self.buffer = _MockBuffer(inputs)

    def read(self, *args: Any) -> str:
        return self._sio.read(*args)

    def readline(self, *args: Any) -> str:
        return self._sio.readline(*args)

    def readlines(self, *args: Any) -> list[str]:
        return self._sio.readlines(*args)

    def __iter__(self) -> Any:
        return iter(self._sio)

    def __next__(self) -> str:
        return next(self._sio)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sio, name)


def _decode_tests(raw: Any) -> Any:
    if isinstance(raw, str):
        s = raw.strip()
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return pickle.loads(zlib.decompress(base64.b64decode(s.encode("utf-8"))))
    return raw


def _run_assert_tests(program: str, tests: list[str], timeout_s: int) -> list[int]:
    results: list[int] = []
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    try:
        for test in tests:
            ns: dict[str, Any] = {"__name__": "__main__"}
            sink = StringIO()
            signal.alarm(max(1, timeout_s))
            try:
                with redirect_stdout(sink), redirect_stderr(sink):
                    exec(compile(program + "\n\n" + str(test), "<solution>", "exec"), ns, ns)
                results.append(1)
            except BaseException:
                results.append(0)
            finally:
                signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    return results


def _stdio_outputs_match(got: str, expected: str) -> bool:
    g = got.strip()
    e = expected.strip()
    if g == e:
        return True
    g_lines = [ln.strip() for ln in g.splitlines() if ln.strip()]
    e_lines = [ln.strip() for ln in e.splitlines() if ln.strip()]
    if g_lines == e_lines:
        return True
    if len(g_lines) == len(e_lines):
        # Token-level + float tolerance comparison matching open-instruct testing_util
        g_toks = g.split()
        e_toks = e.split()
        if g_toks == e_toks:
            return True
        if len(g_toks) == len(e_toks):
            try:
                return all(abs(float(a) - float(b)) <= 1e-4 * max(1.0, abs(float(b))) for a, b in zip(g_toks, e_toks))
            except ValueError:
                pass
    return False


def _run_stdio_tests(program: str, tests: list[dict[str, str]], timeout_s: int) -> list[int]:
    results: list[int] = []
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    orig_stdin = sys.stdin
    try:
        compiled = compile(program, "<solution>", "exec")
    except SyntaxError:
        return [0] * len(tests)
    try:
        for case in tests:
            inp = str(case.get("input", ""))
            exp = str(case.get("output", ""))
            out_buf = StringIO()
            err_buf = StringIO()
            ns: dict[str, Any] = {"__name__": "__main__"}
            sys.stdin = _MockStdin(inp)
            signal.alarm(max(1, timeout_s))
            try:
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    try:
                        exec(compiled, ns, ns)
                    except SystemExit as se:
                        if se.code not in (None, 0):
                            raise
                results.append(1 if _stdio_outputs_match(out_buf.getvalue(), exp) else 0)
            except BaseException:
                results.append(0)
            finally:
                signal.alarm(0)
                sys.stdin = orig_stdin
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    return results


def main() -> int:
    if len(sys.argv) < 4:
        print(json.dumps({"passed": False, "pass_rate": 0.0, "passed_tests": 0, "num_tests": 0, "error": "bad args"}))
        return 1
    mode = sys.argv[1].strip().lower()
    solution_path = Path(sys.argv[2])
    tests_path = Path(sys.argv[3])
    timeout_s = int(float(sys.argv[4])) if len(sys.argv) > 4 else 10

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

    program = solution_path.read_text(encoding="utf-8")
    raw_tests = json.loads(tests_path.read_text(encoding="utf-8"))
    tests = _decode_tests(raw_tests)

    try:
        if mode == "code_stdio":
            if not isinstance(tests, list) or not tests:
                res: list[int] = []
            else:
                res = _run_stdio_tests(program, tests, timeout_s)
        else:
            if not isinstance(tests, list) or not tests:
                res = []
            else:
                res = _run_assert_tests(program, [str(t) for t in tests], timeout_s)
        n_tot = len(res)
        n_ok = sum(res)
        report = {
            "passed": bool(n_tot > 0 and n_ok == n_tot),
            "pass_rate": (float(n_ok) / float(n_tot)) if n_tot > 0 else 0.0,
            "passed_tests": int(n_ok),
            "num_tests": int(n_tot),
        }
    except Exception:
        report = {
            "passed": False,
            "pass_rate": 0.0,
            "passed_tests": 0,
            "num_tests": 0,
            "error": traceback.format_exc()[-400:],
        }

    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
