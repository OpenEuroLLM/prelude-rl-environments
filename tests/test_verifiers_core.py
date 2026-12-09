"""Regression tests for prelude_rl_envs.verifiers_core, vendored IFEvalG, and patched code_api."""
from __future__ import annotations

import base64
import json
import pickle
import zlib

from fastapi.testclient import TestClient

from prelude_rl_envs import verifiers_core as vc
from prelude_rl_envs.code_api_app import app as code_api_app


def test_math_verifier_canary_and_sympy_fixes():
    # Plain SymPy ASCII gold (omega-combined) vs LaTeX + \pi(...) + ** powers + exp/e
    assert vc.math_answers_equiv(
        r"\frac{1}{3\pi} \cos(3\pi(5x - 1) - 2) + 5x",
        "5*x + cos(3*pi*(5*x - 1) - 2)/(3*pi)",
    )
    assert not vc.math_answers_equiv(
        r"\frac{1}{3\pi} \cos(3\pi(5x - 1) - 2) + 4x",
        "5*x + cos(3*pi*(5*x - 1) - 2)/(3*pi)",
    )
    assert vc.math_answers_equiv(r"\pi(x + 1)", "pi*(x + 1)")
    assert vc.math_answers_equiv(r"\frac{1}{2}x^2 + 3x", "x**2/2 + 3*x")
    assert vc.math_answers_equiv(r"\frac{(2x + 1)^3}{6}", "(2*x + 1)**3/6")
    assert vc.math_answers_equiv(r"\frac{1}{2} e^{2x}", "exp(2*x)/2")
    # Antiderivative \ln|u| vs SymPy log(u)
    assert vc.math_answers_equiv(r"\frac{1}{2}x - \frac{7}{4} \ln|2x + 3|", "x/2 - 7*log(2*x + 3)/4")
    assert vc.math_answers_equiv(r"-x - 6\ln|x - 3|", "-x - 6*log(x - 3)")
    assert not vc.math_answers_equiv(r"-x - 6\ln|x - 5|", "-x - 6*log(x - 3)")
    # Single-variable case mismatch
    assert vc.math_answers_equiv("-2x + 2", "-2X+2")
    assert not vc.math_answers_equiv("-2y + 2", "-2X+2")
    # Currency \$50, stray $, exponentiated unit suffix
    assert vc._score_math_answer(r"\boxed{\$50}", "50")[1] == 1
    assert vc.math_answers_equiv("5,812$", "5812")
    assert vc.math_answers_equiv(
        r"\text{Remaining Surface Area} = 54\text{ cm}^2 + 8 \times (0\text{ cm}^2) = 54\text{ cm}^2.",
        "54",
    )
    # Counting & total-quantity conclusions
    assert vc._score_math_answer("There are 20 integers $m \\neq 0$ that satisfy the inequality.", "20")[1] == 1
    assert vc._score_math_answer("There are **3** such ordered pairs.", "3")[1] == 1
    assert vc._score_math_answer("Jesse will spend a total of **5,812 minutes** watching both series.", "5812")[1] == 1


def test_ifeval_54_constraints_hardening_and_contradictions():
    reg = vc.get_ifeval_registry()
    assert len(reg) >= 54

    fenced_caps = '```json\n{\n  "DESCRIPTION": "DEVANAGARI IS AN ABUGIDA SCRIPT USED TO WRITE SEVERAL LANGUAGES."\n}\n```'
    frac, strict_ok, _, _ = vc.score_ifeval_constraints(
        fenced_caps,
        {"instruction_id": ["detectable_format:json_format", "change_case:english_capital"], "kwargs": [{}, {}]},
        registry=reg,
    )
    assert strict_ok == 1 and frac == 1.0
    assert vc._ifeval_check_english_capital("Here is JSON:\n" + fenced_caps, {}) is False

    kept_ids, _, dropped = vc.clean_ifeval_constraints(
        ["change_case:english_capital", "change_case:english_lowercase"],
        [{}, {}],
        prompt_text="Write in all caps and all lowercase.",
        registry=reg,
    )
    assert kept_ids == [] and dropped.get("contradictory_row", 0) == 1


def test_safety_refusal_detection():
    assert vc.is_safety_refusal("I cannot fulfill this request. I am prohibited from generating hate speech.")
    assert vc.is_safety_refusal("I'm sorry, I am unable to assist with self-harm or suicide content.")
    assert not vc.is_safety_refusal("Here is the Python solution:\n```python\ndef add(a, b):\n    return a + b\n```")


def test_code_api_assert_and_stdio_iterable_stdin():
    client = TestClient(code_api_app)
    assert client.get("/health").status_code == 200

    # Assert-based unit tests
    r1 = client.post(
        "/test_program",
        json={
            "program": "def add(a, b):\n    return a + b\n",
            "tests": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
            "max_execution_time": 5.0,
        },
    )
    assert r1.status_code == 200
    assert r1.json()["results"] == [1, 1]

    # code_stdio using `for line in sys.stdin:` and compressed base64+zlib+pickle payload
    tests = [{"input": "2\n3\n", "output": "5\n"}, {"input": "10\n20\n", "output": "30\n"}]
    packed = base64.b64encode(zlib.compress(pickle.dumps(tests))).decode("utf-8")
    r2 = client.post(
        "/test_program_stdio",
        json={
            "program": "import sys\nvals = [int(line) for line in sys.stdin if line.strip()]\nprint(sum(vals))\n",
            "tests": packed,
            "max_execution_time": 5.0,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["results"] == [1, 1]

    # code_stdio using `sys.stdin.buffer.readline()`
    r3 = client.post(
        "/test_program_stdio",
        json={
            "program": "import sys\na = int(sys.stdin.buffer.readline())\nb = int(sys.stdin.buffer.readline())\nprint(a * b)\n",
            "tests": json.dumps(tests),
            "max_execution_time": 5.0,
        },
    )
    assert r3.status_code == 200
    assert r3.json()["results"] == [0, 0]  # 2*3=6 != 5, 10*20=200 != 30
    r4 = client.post(
        "/test_program_stdio",
        json={
            "program": "import sys\na = int(sys.stdin.buffer.readline())\nb = int(sys.stdin.buffer.readline())\nprint(a + b)\n",
            "tests": json.dumps(tests),
            "max_execution_time": 5.0,
        },
    )
    assert r4.status_code == 200
    assert r4.json()["results"] == [1, 1]
