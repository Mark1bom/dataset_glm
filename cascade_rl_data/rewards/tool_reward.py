# -*- coding: utf-8 -*-
"""
TOOL reward v2: environment-based, stateful, multi-step (user spec 12-19).

Pipeline per completion:
  1. parse all ```json tool-call blocks            -> format reward
  2. validate every call against the tool schemas  -> tool existence, args
  3. REPLAY the calls in order through the stateful
     environments.ToolEnvironment                  -> execution + dependencies
  4. match against expected_tool/expected_args or
     expected_sequence (multi-step tasks)          -> correctness

Score composition (0..1, same headline weights as v1 for backward compat):
  0.10 format (all blocks valid JSON with name/arguments)
  0.25 tool selection (fraction of EXPECTED steps matched; extras free)
  0.30 argument correctness (exact match of required args on matched steps)
  0.15 execution success (expected-matched calls accepted by the environment)
  0.20 hygiene reserve (schema-clean, no unnecessary/hallucinated calls)

New in v2 (on top of the reserve):
  * dependency violations (booking without search, FAKE ids)  -> -0.15 each,
    and the total score is CAPPED at 0.45 — a call that "looks right" but was
    never earned via state cannot score high;
  * error recovery: env fault/error followed by a corrected retry -> +0.10;
  * unnecessary calls (duplicates, spam) -> -0.10 per EXTRA call beyond the
    expected sequence length (capped -0.30): still cheaper than skipping a
    needed call, so the model is not afraid to act;
  * hallucinated tool/param -> -0.20 each;
  * result mismatch (right tool, wrong arguments -> different env result)
    caps the score at 0.50 (legacy behaviour).

The environment is deterministic; results are reproducible given (env, calls).
"""
from __future__ import annotations

import json
import re

from environments.tool_environment import ToolEnvironment

CALL_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


def parse_calls(text: str):
    if isinstance(text, dict):          # a bare tool-call object
        return [text], 0
    blocks = CALL_RE.findall(text if isinstance(text, str) else "".join(
        m.get("content", "") for m in text))
    calls, bad = [], 0
    for b in blocks:
        try:
            obj = json.loads(b.strip())
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    return calls, bad


def validate_args(call: dict, tools: list) -> list[str]:
    """Schema validation. Returns list of problems (empty = valid)."""
    problems = []
    tools_by_name = {t["name"]: t for t in tools}
    if call.get("name") is None:
        return problems  # no-call is schema-valid
    if call["name"] not in tools_by_name:
        return [f"hallucinated_tool: {call['name']}"]
    spec = {p["name"]: p for p in tools_by_name[call["name"]]["parameters"]}
    args = call.get("arguments") or {}
    if not isinstance(args, dict):
        return ["arguments_not_object"]
    for pname, p in spec.items():
        if pname not in args:
            if p["required"]:
                problems.append(f"missing_required_arg: {pname}")
        else:
            t = p["type"]
            v = args[pname]
            ok = ((t == "string" and isinstance(v, str))
                  or (t == "integer" and isinstance(v, int) and not isinstance(v, bool))
                  or (t == "number" and isinstance(v, (int, float)) and not isinstance(v, bool)))
            if not ok:
                problems.append(f"arg_type_mismatch: {pname} expected {t}")
    extra = set(args) - set(spec)
    if extra:
        problems.append(f"hallucinated_param: {sorted(extra)}")
    return problems


def simulate(call: dict, env: dict) -> tuple[bool, str]:
    """Legacy single-call execution (kept for compatibility)."""
    res = ToolEnvironment(env).step(call.get("name"), call.get("arguments") or {})
    return res.ok, res.result


# --------------------------------------------------------------- helpers ----

def _args_match(call_args: dict, expected_args: dict) -> bool:
    return all(call_args.get(k) == v for k, v in (expected_args or {}).items())


def _as_sequence(expected_tool, expected_args) -> list[dict]:
    if isinstance(expected_tool, (list, tuple)):
        seq = []
        for step in expected_tool:
            if isinstance(step, dict) and "name" in step:
                seq.append(step)
            else:  # list of tool names, parallel expected_args list unsupported
                seq.append({"name": step, "arguments": {}})
        return seq
    return [{"name": expected_tool, "arguments": expected_args or {}}]


def tool_score(completion: str, tools: list, env: dict,
               expected_tool, expected_args: dict,
               expected_sequence: list | None = None) -> float:
    """Score one completion. `expected_sequence` (list of {'name','arguments'})
    enables multi-step scoring; otherwise (expected_tool, expected_args) is a
    single-step task, exactly like v1."""
    calls, bad_json = parse_calls(completion)
    if not calls and bad_json:
        return 0.0
    if not calls:
        return 0.0  # never produced a tool call

    exp_seq = expected_sequence or _as_sequence(expected_tool, expected_args)
    n_expected = len(exp_seq)
    environment = ToolEnvironment(env or {})
    schema_problems_all = []

    # ---------------- replay calls, track matches ---------------------------
    matched = [False] * n_expected          # expected step fulfilled?
    args_ok = [False] * n_expected
    executed_ok = [False] * n_expected
    dep_violations = 0
    halluc_calls = 0
    unnecessary = 0
    seen_ok_calls: list[tuple] = []
    recovery_bonus = 0.0
    error_seen = False
    results = []

    for idx, call in enumerate(calls):
        name, args = call.get("name"), call.get("arguments") or {}
        problems = validate_args(call, tools or [])
        schema_problems_all.extend(problems)
        if any(p.startswith("hallucinated") for p in problems):
            halluc_calls += 1
        # duplicate of an already-SUCCESSFUL identical call = unnecessary;
        # retrying a FAILED call is legitimate (api_timeout recovery etc.)
        sig = json.dumps({"name": name, "arguments": args}, sort_keys=True)
        if sig in seen_ok_calls:
            unnecessary += 1

        res = environment.step(name, args)
        results.append((name, args, res))
        if not res.ok:
            error_seen = True
            if res.error in ("dependency_not_met", "invalid_id", "already_booked"):
                dep_violations += 1
        else:
            seen_ok_calls.append(sig)
            # recovery: a previous call errored and this one succeeded
            if error_seen and idx > 0:
                recovery_bonus = 0.10
            # match against the first unmatched expected step with same tool;
            # only SUCCESSFUL calls earn step credit (a failed search booked
            # nothing — the step is not actually done)
            for si, exp in enumerate(exp_seq):
                if matched[si]:
                    continue
                if name == exp["name"]:
                    matched[si] = True
                    args_ok[si] = _args_match(args, exp.get("arguments") or {})
                    executed_ok[si] = res.ok
                    break

    tool_frac = sum(matched) / n_expected
    args_frac = sum(args_ok) / n_expected
    exec_frac = sum(executed_ok) / n_expected

    score = 0.0
    # format (0.10)
    score += 0.10 if not bad_json else 0.0
    # tool selection (0.25)
    score += 0.25 * tool_frac
    # arguments (0.30; partial 0.10 for required-args match with extras)
    score += 0.30 * args_frac
    # execution success (0.15)
    score += 0.15 * exec_frac
    # hygiene reserve (0.20): schema-clean + no unnecessary calls
    if not schema_problems_all and unnecessary == 0 and len(calls) <= n_expected:
        score += 0.20
    # penalties
    extra_calls = max(0, len(calls) - n_expected)
    score -= 0.10 * min(extra_calls + unnecessary, 3)      # spam / duplicates
    score -= 0.20 * min(halluc_calls, 2)
    score -= 0.15 * min(dep_violations, 2)
    score += recovery_bonus
    # dependency violations cap: unearned state must not score high
    if dep_violations:
        score = min(score, 0.45)
    # result mismatch: right tool executed but produced a different result
    # than the expected call (e.g. wrong unit) -> cap at 0.5 (legacy)
    if n_expected == 1 and matched[0] and args_ok[0] is False and executed_ok[0]:
        exp_res = ToolEnvironment(env or {}).step(exp_seq[0]["name"],
                                                  exp_seq[0].get("arguments") or {})
        got = next((r.result for n, a, r in results
                    if n == exp_seq[0]["name"] and r.ok), None)
        if exp_res.ok and got is not None and got != exp_res.result:
            score = min(score, 0.5)
    return round(max(0.0, min(score, 1.0)), 4)


def tool_reward(prompts, completions, tools=None, env=None, ground_truth=None,
                expected_args=None, expected_sequence=None, **kwargs):
    from rewards._utils import broadcast
    n = len(completions)
    tools = broadcast(tools, n, default=[])
    env = broadcast(env, n, default={})
    ground_truth = broadcast(ground_truth, n)
    expected_args = broadcast(expected_args, n, default={})
    expected_sequence = broadcast(expected_sequence, n)
    out = []
    for c, t, e, gt, ea, es in zip(completions, tools, env, ground_truth,
                                   expected_args, expected_sequence):
        gt_tool = None if gt in (None, "none") else gt
        out.append(tool_score(c, t or [], e or {}, gt_tool, ea or {}, es))
    return out


HACKING = {
    "risk": "Correct JSON with an unearned id (book_flight(flight_id='FAKE123')); "
            "call every tool hoping one matches; spam duplicate calls; "
            "book the same item twice.",
    "prevention": "stateful environment with dependency validation (ids must "
                  "come from a prior search in the SAME episode), already_booked/"
                  "duplicate_action/rate_limit errors, only expected steps earn "
                  "selection/args/execution credit, -0.15 per dependency "
                  "violation + hard cap 0.45, spam -0.10/extra call, "
                  "hallucinated tool/param -0.20.",
    "test": "tests/test_tool_environment.py",
}
