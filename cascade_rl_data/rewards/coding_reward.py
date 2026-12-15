# -*- coding: utf-8 -*-
"""
CODING reward: sandbox-execution based (execution > judge).

run_tests(code, tests, timeout_s) executes the candidate code in a *fresh
subprocess* with:
  * wall-clock timeout per test (kill on infinite loops),
  * memory limit (RLIMIT_AS) and CPU-time limit (RLIMIT_CPU),
  * banned-import + dangerous-op scan (AST) before execution,
  * no network (subprocess/socket imports banned).

Reward (grpo-style, 0..1):
  all tests (visible+hidden) pass        -> 1.0
  partial: 0.3 * visible_frac + 0.7 * hidden_frac, plus all-pass bonus
  runs but no test passes                -> 0.1
  syntax error / import violation        -> 0.0

Hidden tests carry the larger weight: a model that hardcodes the visible
examples cannot reach a high score (see HACKING below and test_rewards.py).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap

BANNED_MODULES = {"os", "sys", "subprocess", "socket", "shutil", "ctypes",
                  "importlib", "pathlib", "requests", "urllib", "http", "pickle",
                  "multiprocessing", "threading", "signal", "resource", "eval",
                  "builtins", "gc", "platform", "io"}
BANNED_ATTRS = {"__import__", "globals", "locals", "exec", "eval", "compile", "open"}
BANNED_SYNTAX = {"Import": None}  # handled via AST below

WORKER = r'''
import json, sys, resource
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
payload = json.loads(sys.stdin.read())
code, tests = payload["code"], payload["tests"]
out = {"results": [], "error": None}
ns = {}
try:
    exec(compile(code, "<candidate>", "exec"), {"__name__": "__sandbox__"}, ns)
except BaseException as e:
    out["error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(out)); sys.exit(0)
fn = ns.get(payload["fn"])
if not callable(fn):
    out["error"] = f"function {payload['fn']} not found"
    print(json.dumps(out)); sys.exit(0)
for t in tests:
    try:
        got = fn(*t["args"], **t.get("kwargs", {}))
        out["results"].append({"pass": got == t["expected"], "got": repr(got)[:200]})
    except BaseException as e:
        out["results"].append({"pass": False, "got": f"{type(e).__name__}: {e}"[:200]})
print(json.dumps(out))
'''


def static_check(code: str) -> str | None:
    """Return a violation description or None if the code is allowed."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax_error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BANNED_MODULES:
                    return f"banned_import: {a.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in BANNED_MODULES:
                return f"banned_import: {node.module}"
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in {"exec", "eval", "compile", "__import__", "open"}:
                return f"banned_call: {f.id}"
            if isinstance(f, ast.Attribute) and f.attr in BANNED_ATTRS:
                return f"banned_attr: {f.attr}"
    return None


def run_tests(code: str, tests: list, fn: str = "solve", timeout_s: float = 6.0) -> dict:
    """Execute candidate against tests in a fresh sandbox subprocess."""
    violation = static_check(code)
    if violation:
        return {"passed": 0, "total": len(tests), "error": violation, "score_case": 0.0}
    payload = json.dumps({"code": code, "tests": tests, "fn": fn})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", WORKER],
            input=payload, capture_output=True, text=True, timeout=timeout_s)
        out_raw = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        out = json.loads(out_raw) if out_raw else {"error": f"no output (rc={proc.returncode})"}
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": len(tests), "error": "timeout", "score_case": 0.0}
    except json.JSONDecodeError:
        return {"passed": 0, "total": len(tests), "error": "sandbox crashed", "score_case": 0.0}
    if out.get("error"):
        return {"passed": 0, "total": len(tests), "error": out["error"], "score_case": 0.0}
    results = out["results"]
    passed = sum(1 for r in results if r["pass"])
    return {"passed": passed, "total": len(tests), "results": results, "error": None}


def extract_code(completion: str) -> str | None:
    """Pull the first ```python block out of a completion."""
    import re
    m = re.search(r"```(?:python)?\s*\n(.*?)```", completion, re.DOTALL)
    return m.group(1) if m else None


def coding_score(completion: str, tests: list, hidden_tests: list, fn: str = "solve") -> float:
    """0..1 GRPO reward for the CODING domain."""
    code = extract_code(completion)
    if code is None:
        return 0.0
    if not (tests or hidden_tests):
        return 0.0
    vis = run_tests(code, tests, fn) if tests else None
    hid = run_tests(code, hidden_tests, fn) if hidden_tests else None
    if (vis and vis["error"]) or (hid and hid["error"]):
        err = (vis or hid)["error"]
        return 0.0 if err.startswith(("syntax_error", "banned_")) else 0.1
    vfrac = (vis["passed"] / vis["total"]) if vis and vis["total"] else 0.0
    hfrac = (hid["passed"] / hid["total"]) if hid and hid["total"] else 0.0
    score = 0.3 * vfrac + 0.7 * hfrac
    if vfrac == 1.0 and hfrac == 1.0:
        score = 1.0
    return round(score, 4)


def coding_reward(prompts, completions, tests=None, hidden_tests=None,
                  ground_truth=None, **kwargs):
    """TRL GRPOTrainer reward callable for the CODING domain.

    Dataset columns `tests` / `hidden_tests` / `ground_truth` (function name)
    are forwarded as kwargs by GRPOTrainer.
    """
    tests = tests or [None] * len(completions)
    hidden_tests = hidden_tests or [None] * len(completions)
    ground_truth = ground_truth or ["solve"] * len(completions)
    return [coding_score(c, t or [], h or [], fn)
            for c, t, h, fn in zip(completions, tests, hidden_tests, ground_truth)]


HACKING = {
    "risk": "Hardcode visible-test answers; return special-cased outputs; "
            "infinite loop to stall training; import os to read the environment.",
    "prevention": "hidden tests weighted 0.7 (drawn from different parameter region), "
                  "fresh subprocess per run, wall-clock + CPU + memory limits, "
                  "AST ban on dangerous imports/calls, -I python worker.",
    "test": "rewards/test_rewards.py::test_coding_hacking",
}
