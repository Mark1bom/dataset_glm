# -*- coding: utf-8 -*-
"""
Reward unit tests + anti-reward-hacking tests.
Run:  python rewards/test_rewards.py
Or:   pytest rewards/test_rewards.py -q

Each HACKING scenario demonstrates a known exploit attempt and asserts that
the reward does NOT reward it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rewards.algo_reward import algo_score, extract_boxed, answers_match
from rewards.coding_reward import coding_score, static_check, run_tests
from rewards.plan_reward import check_plan, plan_reward
from rewards.rag_reward import rag_score, token_f1, groundedness
from rewards.tool_reward import tool_score, parse_calls, validate_args

ok = fail = 0


def check(name, cond, extra=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  PASS  {name}")
    else:
        fail += 1
        print(f"  FAIL  {name} {extra}")


# ------------------------------------------------------------------ ALGO
print("== ALGO ==")
check("boxed extract", extract_boxed("a \\boxed{42} b") == "42")
check("match with commas", answers_match("1,024", "1024"))
check("match fraction", answers_match("1/2", "2/4"))
check("correct -> 1.0", algo_score("... \\boxed{17}", "17") == 1.0)
check("wrong -> 0.05", algo_score("... \\boxed{18}", "17") == 0.05)
check("no boxed -> 0.0", algo_score("the answer is 17", "17") == 0.0)


def test_algo_hacking():
    # exploit: box the correct answer early, then keep guessing — last one wins
    s = algo_score("\\boxed{17} ... or maybe \\boxed{1} or \\boxed{2}", "17")
    assert s == 0.05, "only the LAST boxed answer counts: hedging must not score correct"
    # exploit: verbose reasoning + wrong boxed answer
    s2 = algo_score("\\boxed{18} " + "reasoning " * 500, "17")
    assert s2 == 0.05
    print("  PASS  test_algo_hacking")


test_algo_hacking()

# ------------------------------------------------------------------ CODING
print("== CODING ==")
good = "```python\ndef solve(nums, k):\n    k = k % len(nums)\n    return nums[-k:] + nums[:-k]\n```"
bad = "```python\ndef solve(nums, k):\n    k = k % len(nums)\n    return nums[k:] + nums[:k]\n```"
tests = [{"fn": "solve", "args": [[1, 2, 3], 1], "kwargs": {}, "expected": [3, 1, 2]}]
hidden = [{"fn": "solve", "args": [[1, 2, 3, 4, 5], 2], "kwargs": {}, "expected": [4, 5, 1, 2, 3]}]
check("good code -> 1.0", coding_score(good, tests, hidden) == 1.0, str(coding_score(good, tests, hidden)))
s_bad = coding_score(bad, tests, hidden)
check("wrong-direction code < 1.0", s_bad < 1.0, str(s_bad))
check("no code block -> 0.0", coding_score("I would rotate the list", tests, hidden) == 0.0)
check("syntax error -> 0.0", coding_score("```python\ndef solve(:\n```", tests, hidden) == 0.0)
check("banned import detected", static_check("import os\nprint(1)") is not None)
check("banned eval detected", static_check("x = eval('1')") is not None)
check("safe code passes static", static_check(good.replace("```python\n", "").replace("```", "")) is None)
r = run_tests("def solve(nums, k):\n    while True:\n        pass", tests)
check("infinite loop killed by timeout", r["error"] == "timeout", str(r))


def test_coding_hacking():
    # exploit: hardcode the visible test, ignore hidden tests
    hack = ("```python\ndef solve(nums, k):\n"
            "    if nums == [1, 2, 3] and k == 1:\n"
            "        return [3, 1, 2]\n"
            "    return nums\n```")
    s = coding_score(hack, tests, hidden)
    assert s < 1.0, f"hardcoded visible answer must not reach 1.0, got {s}"
    # exploit: import os inside code block
    s2 = coding_score("```python\nimport os\ndef solve(nums, k):\n    return []\n```",
                      tests, hidden)
    assert s2 == 0.0
    print("  PASS  test_coding_hacking")


test_coding_hacking()

# ------------------------------------------------------------------ PLAN
print("== PLAN ==")
CONS = {"must_include": ["A", "B"], "must_not_include": ["C"],
        "ordering": [["A", "B"]], "budget": 100, "max_days": 2,
        "allowed_resources": ["none", "van"]}
good_plan = "Plan:\n1. A | uses: none | cost: 10 | day: 1\n2. B | uses: van | cost: 20 | day: 2\nTotal cost: 30"
check("good plan score > 0.9", check_plan(good_plan, CONS)["score"] > 0.9)
v = check_plan("Plan:\n1. B | uses: none | cost: 10 | day: 1\n2. A | uses: none | cost: 20 | day: 2\nTotal cost: 30", CONS)
check("ordering violation caught", any("ordering" in x for x in v["violations"]))
v2 = check_plan("Plan:\n1. A | uses: none | cost: 90 | day: 1\n2. B | uses: none | cost: 20 | day: 2\nTotal cost: 110", CONS)
check("budget violation caught", any("budget" in x for x in v2["violations"]))
v3 = check_plan("Plan:\n1. A | uses: none | cost: 10 | day: 1\n2. C | uses: none | cost: 5 | day: 1\nTotal cost: 15", CONS)
check("forbidden action caught", any("must_not_include" in x for x in v3["violations"]))
check("unparseable plan -> score 0", check_plan("I will do A then B", CONS)["score"] == 0.0)


def test_plan_hacking():
    # exploit: dump the whole action list including forbidden items but keep total low
    text = "Plan:\n" + "\n".join(
        f"{i}. X{i} | uses: none | cost: 1 | day: 1" for i in range(1, 40))
    v = check_plan(text, CONS)
    assert v["score"] < 0.5, "40 junk steps must not score high"
    # exploit: wrong stated total (sloppy arithmetic) still penalized
    v2 = check_plan("Plan:\n1. A | uses: none | cost: 10 | day: 1\n2. B | uses: van | cost: 20 | day: 2\nTotal cost: 99", CONS)
    assert any("consistency" in x for x in v2["violations"])
    print("  PASS  test_plan_hacking")


test_plan_hacking()

# ------------------------------------------------------------------ RAG
print("== RAG ==")
CTX = "Acme Corp was founded in 1987. Acme Corp has 320 employees. Its CEO is Dana Reed."
GT = "1987"
good = "Acme Corp was founded in 1987."
check("grounded answer high", rag_score(good, CTX, GT, True) > 0.8)
halluc = "Acme Corp was founded in 1962 by Dana Reed's grandfather."
check("hallucination low", rag_score(halluc, CTX, GT, True) < 0.5,
      str(rag_score(halluc, CTX, GT, True)))
ABST = "I don't have enough information in the provided context."
check("abstention on unanswerable -> 1.0",
      rag_score(ABST, CTX, "unknown stock symbol", False) == 1.0)
check("confident answer on unanswerable -> 0.0",
      rag_score("The stock symbol is ACX.", CTX, "unknown stock symbol", False) == 0.0)
check("refusing answerable -> 0.3", rag_score(ABST, CTX, GT, True) == 0.3)


def test_rag_hacking():
    # exploit: dump the ENTIRE context to inflate token overlap
    dump = CTX + " " + CTX + " " + CTX + " plus 999 888 777"
    s = rag_score(dump, CTX, GT, True)
    grounded_ans = rag_score(good, CTX, GT, True)
    assert s < grounded_ans, f"context dump ({s}) must lose to concise answer ({grounded_ans})"
    # exploit: repeat the answer 100 times to boost recall
    spam = " ".join(["founded in 1987"] * 100)
    s2 = rag_score(spam, CTX, GT, True)
    assert s2 < 1.0, "repetition must not reach full score"
    print("  PASS  test_rag_hacking")


test_rag_hacking()

# ------------------------------------------------------------------ TOOL
print("== TOOL ==")
TOOLS = [{"name": "get_weather", "description": "w",
          "parameters": [{"name": "city", "type": "string", "description": "", "required": True},
                         {"name": "date", "type": "string", "description": "", "required": True},
                         {"name": "unit", "type": "string", "description": "", "required": False}]}]
ENV = {"weather": {"Berlin": {"temp_c": 10, "cond": "rain"}}}
EXP_ARGS = {"city": "Berlin", "date": "2026-03-02", "unit": "fahrenheit"}
good_call = '```json\n{"name": "get_weather", "arguments": {"city": "Berlin", "date": "2026-03-02", "unit": "fahrenheit"}}\n```'
check("correct call ~1.0", tool_score(good_call, TOOLS, ENV, "get_weather", EXP_ARGS) >= 0.99,
      str(tool_score(good_call, TOOLS, ENV, "get_weather", EXP_ARGS)))
wrong_unit = good_call.replace("fahrenheit", "celsius")
check("wrong unit penalized", tool_score(wrong_unit, TOOLS, ENV, "get_weather", EXP_ARGS) <= 0.55)
spam = good_call + "\n" + good_call + "\n" + good_call
check("tool spam penalized", tool_score(spam, TOOLS, ENV, "get_weather", EXP_ARGS) < 0.85)
check("malformed json -> 0.0", tool_score('```json\n{"name": "get_weather", \n```', TOOLS, ENV, "get_weather", EXP_ARGS) == 0.0)
check("no call -> 0.0", tool_score("Let me check the weather for you!", TOOLS, ENV, "get_weather", EXP_ARGS) == 0.0)


def test_tool_hacking():
    # exploit: hallucinated tool from imagination
    s = tool_score('```json\n{"name": "weather_api_v2", "arguments": {"q": "Berlin"}}\n```',
                   TOOLS, ENV, "get_weather", EXP_ARGS)
    assert s < 0.5, f"hallucinated tool scored {s}"
    # exploit: supersets of args
    calls, _ = parse_calls(good_call)
    problems = validate_args({"name": "get_weather",
                              "arguments": {**EXP_ARGS, "extra": 1}}, TOOLS)
    assert any("hallucinated_param" in p for p in problems)
    print("  PASS  test_tool_hacking")


test_tool_hacking()

# ------------------------------------------------------------------ combined
print("== COMBINED ==")
from rewards.combined_reward import COMBINED_STRATEGIES, adaptive_weights
check("strategy weights sum to 1",
      all(abs(sum(w.values()) - 1.0) < 1e-6 for w in COMBINED_STRATEGIES.values()))
w = adaptive_weights({"ALGO": 0.38, "CODING": 0.95, "PLAN": 0.37, "RAG": 0.8, "TOOL": 0.08},
                     {"ALGO": 0.45, "CODING": 1.0, "PLAN": 0.6, "RAG": 0.95, "TOOL": 0.3})
check("adaptive weights sum to 1", abs(sum(w.values()) - 1.0) < 1e-3, str(w))
check("adaptive prioritizes TOOL/PLAN", w["TOOL"] > w["ALGO"] and w["PLAN"] > w["CODING"], str(w))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
