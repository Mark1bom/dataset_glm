# -*- coding: utf-8 -*-
"""
TOOL reward: environment-based (execution > judge).

Pipeline per completion:
  1. parse exactly ONE ```json tool-call block      -> format reward
  2. validate against the available tool schemas    -> tool existence, args
  3. execute against the deterministic environment  -> successful call?
  4. compare to expected tool + arguments           -> correctness

Score composition (0..1):
  0.10 valid format (one json block, dict with name/arguments)
  0.30 correct tool (None expected == no call needed)
  0.25 correct arguments (exact match of required args)
  0.15 successful environment execution (simulator accepted the call)
  0.20 no penalties (hallucinated tool, invalid JSON, tool spam <= 1 call)

The simulator is deterministic: weather/quotes/rates come from the `env`
state passed through the dataset column `env`, so execution is reproducible.
"""
from __future__ import annotations

import json
import re

CALL_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


def parse_calls(text: str):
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
    """Deterministic environment execution. Returns (success, result)."""
    name, args = call.get("name"), call.get("arguments") or {}
    if name is None:
        return True, "no_call"
    try:
        if name == "get_weather":
            w = env.get("weather", {}).get(args["city"])
            if w is None:
                return False, "unknown_city"
            unit = args.get("unit", "celsius")
            temp = w["temp_c"] * 9 / 5 + 32 if unit == "fahrenheit" else w["temp_c"]
            return True, f"{temp:.0f} {'F' if unit == 'fahrenheit' else 'C'}, {w['cond']}"
        if name == "get_time":
            return (args.get("city") in env.get("weather", {}), "12:00 local")
        if name == "get_air_quality":
            return (args.get("city") in env.get("weather", {}), "AQI 42, good")
        if name == "get_rate":
            r = env.get("rates", {})
            ok = args.get("base") in r and args.get("quote") in r
            return (ok, f"{r[args['base']] / r[args['quote']]:.4f}" if ok else "unsupported")
        if name == "convert":
            r = env.get("rates", {})
            ok = args.get("base") in r and args.get("quote") in r
            if not ok:
                return False, "unsupported_currency"
            amt = float(args.get("amount", 0))
            return True, f"{amt * r[args['base']] / r[args['quote']]:.2f} {args['quote']}"
        if name == "list_currencies":
            return True, ", ".join(env.get("rates", {}))
        if name == "create_event":
            ok = all(k in args for k in ("title", "date", "time", "duration_min"))
            return (ok, f"event created: {args.get('title')}" if ok else "missing fields")
        if name == "list_events":
            return True, f"{len(env.get('events', {}))} events on {args.get('date')}"
        if name == "delete_event":
            return (args.get("event_id") in env.get("events", {}), "deleted")
        if name == "search_flights":
            fs = env.get("flights", {}).get(args.get("date"))
            return (fs is not None, ", ".join(fs) if fs else "no flights")
        if name == "book_flight":
            if "flight_id" not in args:
                return False, "booking requires a flight id from a prior search"
            return True, f"booked {args['flight_id']}"
        if name == "get_baggage_policy":
            return True, "1 carry-on + 1 checked bag"
        if name == "get_quote":
            q = env.get("quotes", {}).get(args.get("ticker"))
            return (q is not None, str(q) if q is not None else "unknown ticker")
        if name == "get_history":
            q = env.get("quotes", {}).get(args.get("ticker"))
            return (q is not None and isinstance(args.get("days"), int),
                    str([q] * args["days"]) if q else "unknown ticker")
        if name == "search_hotels":
            hs = env.get("hotels", {}).get(args.get("city"))
            return (hs is not None, ", ".join(hs) if hs else "no hotels")
        if name == "book_hotel":
            return ("hotel_id" in args, f"booked {args.get('hotel_id')}")
    except (KeyError, TypeError, ValueError) as e:
        return False, f"execution_error: {type(e).__name__}"
    return False, "unknown_tool"


def tool_score(completion: str, tools: list, env: dict,
               expected_tool: str | None, expected_args: dict) -> float:
    calls, bad_json = parse_calls(completion)
    if not calls and bad_json:
        return 0.0
    if not calls:
        return 0.0  # never produced a tool call
    score = 0.0
    call = calls[-1]
    # format (0.10)
    score += 0.10 if not bad_json else 0.0
    # correct tool (0.25)
    if call.get("name") == expected_tool:
        score += 0.25
    # arguments (0.30; partial 0.10 if required args match but extras/superset)
    if expected_tool is not None and call.get("name") == expected_tool:
        args_ok = all(call.get("arguments", {}).get(k) == v
                      for k, v in expected_args.items())
        extra_penalty = len(set(call.get("arguments", {})) - set(expected_args))
        score += 0.30 if args_ok and extra_penalty == 0 else (0.10 if args_ok else 0.0)
    elif expected_tool is None and call.get("name") is None:
        score += 0.30
    # environment execution (0.15)
    ok, res = simulate(call, env or {})
    score += 0.15 if ok else 0.0
    # environment answer check: executed fine but produced a DIFFERENT result
    # than the expected call (e.g. wrong unit) -> cap the final score at 0.5
    result_mismatch = False
    if expected_tool is not None and call.get("name") == expected_tool:
        _, exp_res = simulate({"name": expected_tool, "arguments": expected_args}, env or {})
        result_mismatch = ok and res != exp_res
    # penalties: spam (multiple calls), hallucinated tool/params (0.20 reserve)
    problems = validate_args(call, tools or [])
    if not problems and len(calls) == 1:
        score += 0.20
    if len(calls) > 1:
        score -= 0.10 * (len(calls) - 1)
    if any(p.startswith("hallucinated") for p in problems):
        score -= 0.20
    if result_mismatch:
        score = min(score, 0.5)
    return round(max(0.0, min(score, 1.0)), 4)


def tool_reward(prompts, completions, tools=None, env=None, ground_truth=None,
                expected_args=None, **kwargs):
    tools = tools or [None] * len(completions)
    env = env or [None] * len(completions)
    ground_truth = ground_truth or [None] * len(completions)
    expected_args = expected_args or [None] * len(completions)
    return [tool_score(c, t or [], e or {}, gt if gt != "none" else None, ea or {})
            for c, t, e, gt, ea in zip(completions, tools, env, ground_truth, expected_args)]


HACKING = {
    "risk": "Call every tool hoping one matches; emit many redundant calls; "
            "pad arguments to trip string matching.",
    "prevention": "only the LAST call is scored, >1 calls cost 0.10 each, "
                  "hallucinated tool/params cost 0.20, args must match exactly "
                  "(no credit for supersets), schema validation is strict.",
    "test": "rewards/test_rewards.py::test_tool_hacking",
}
