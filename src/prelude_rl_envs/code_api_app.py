"""Patched FastAPI/uvicorn code execution server for fast bulk verification (assert + stdio tests).

Applies two critical production fixes automatically on import:
1. Preimports heavy scientific modules (numpy/scipy/pandas/sympy/networkx) with single-threaded BLAS
   before using ``fork`` multiprocessing per test, avoiding 64-thread BLAS deadlocks and import overhead.
2. Preserves harmless builtins/os calls (``os.putenv``, ``os.getcwd``, ``exit``, ``quit``) inside
   ``reliability_guard`` so legitimate solutions using ``sys.exit``/``exit`` or ``numpy`` do not crash.
"""
from __future__ import annotations

import argparse
import builtins
import importlib
import logging
import multiprocessing
import os
import tempfile
from functools import wraps
from typing import Any, Callable

from prelude_rl_envs.code_utils import code_utils as _code_utils

_PREIMPORT_DEFAULT = (
    "numpy scipy scipy.optimize scipy.special scipy.spatial scipy.stats scipy.integrate "
    "scipy.linalg scipy.signal scipy.sparse pandas sympy networkx"
)


def _guard_keeping_harmless_calls(guard: Callable[..., Any]) -> Callable[..., Any]:
    putenv, getcwd = os.putenv, os.getcwd

    def leave(code: Any = None) -> None:
        raise SystemExit(code)

    @wraps(guard)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        result = guard(*args, **kwargs)
        os.putenv, os.getcwd = putenv, getcwd
        builtins.exit = builtins.quit = leave
        return result

    return guarded


def _preimport_scientific_stack() -> tuple[str, ...]:
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")
    tempfile.gettempdir()
    loaded: list[str] = []
    raw = os.environ.get("PRELUDE_CODE_API_PREIMPORT", _PREIMPORT_DEFAULT)
    for name in raw.replace(",", " ").split():
        try:
            importlib.import_module(name)
        except Exception as err:
            logging.getLogger("prelude_rl_envs.code_api").debug("skip preimport %s: %r", name, err)
        else:
            loaded.append(name)
    return tuple(loaded)


def _apply_fork_patches() -> None:
    if getattr(_code_utils, "_prelude_fork_patched", False):
        return
    if "fork" in multiprocessing.get_all_start_methods():
        _code_utils.multiprocessing = multiprocessing.get_context("fork")
    _code_utils.reliability_guard = _guard_keeping_harmless_calls(_code_utils.reliability_guard)
    _code_utils._prelude_preimported = _preimport_scientific_stack()
    _code_utils._prelude_fork_patched = True


_apply_fork_patches()

from prelude_rl_envs.code_utils.api import app  # noqa: E402, F401


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the patched Prelude code_api FastAPI server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args()

    import uvicorn

    uvicorn.run(
        "prelude_rl_envs.code_api_app:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
