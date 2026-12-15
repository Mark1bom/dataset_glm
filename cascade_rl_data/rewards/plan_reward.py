# -*- coding: utf-8 -*-
"""
PLAN reward + constraint checker.

parse_plan()      -> structured steps or None (format validity)
check_plan()      -> {"parsed", "violations", "satisfied", "score", "total_cost"}
plan_reward()     -> GRPO reward callable (TRL signature)

Reward composition (per example):
  R = 0.35 * constraint_satisfaction
    + 0.20 * format_validity
    + 0.20 * logical_consistency (stated total == sum of step costs)
    + 0.15 * must_include coverage (counted separately so partial credit is honest)
    + 0.10 * plan usefulness (non-empty, reasonable step count)

Constraint satisfaction is objective (regex-parse + set/rule checks).
No LLM judge is needed; `constraints` travels with the example via kwargs.
"""
from __future__ import annotations

import re

STEP_RE = re.compile(
    r"^(\d+)\.\s(.+?)\s\|\suses:\s(.+?)\s\|\scost:\s(\d+)\s\|\sday:\s(\d+)$"
)
TOTAL_RE = re.compile(r"^Total cost:\s*(\d+)\s*$")


def parse_plan(text: str):
    """Parse the mandated plan format. Returns (steps, stated_total) or None."""
    steps = []
    stated_total = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = TOTAL_RE.match(line)
        if m:
            stated_total = int(m.group(1))
            continue
        if line.lower().startswith("plan:"):
            continue
        m = STEP_RE.match(line)
        if not m:
            return None
        idx, name, res, cost, day = m.groups()
        steps.append({"idx": int(idx), "name": name.strip(), "uses": res.strip(),
                      "cost": int(cost), "day": int(day)})
    if stated_total is None or not steps:
        return None
    return steps, stated_total


def check_plan(text: str, constraints: dict) -> dict:
    """Machine-check a plan against a constraint object."""
    parsed = parse_plan(text)
    if parsed is None:
        return {"parsed": False, "violations": ["format: plan does not match required format"],
                "satisfied": [], "score": 0.0, "total_cost": 0}
    steps, stated_total = parsed
    names = [s["name"] for s in steps]
    violations, satisfied = [], []

    missing = [a for a in constraints.get("must_include", []) if a not in names]
    if missing:
        violations.append(f"must_include: missing {missing}")
    else:
        satisfied.append("must_include")

    for a in constraints.get("must_not_include", []):
        if a in names:
            violations.append(f"must_not_include: contains forbidden '{a}'")
    if not violations:
        satisfied.append("must_not_include")

    for before, after in constraints.get("ordering", []):
        if before in names and after in names:
            if names.index(before) > names.index(after):
                violations.append(f"ordering: '{before}' must come before '{after}'")
        elif before in names or after in names:
            violations.append(f"ordering: pair ({before}, {after}) incomplete")
    if not any(v.startswith("ordering") for v in violations):
        satisfied.append("ordering")

    total = sum(s["cost"] for s in steps)
    if total > constraints.get("budget", 10 ** 9):
        violations.append(f"budget: total {total} exceeds {constraints['budget']}")
    else:
        satisfied.append("budget")

    max_day = max(s["day"] for s in steps)
    if max_day > constraints.get("max_days", 10 ** 9):
        violations.append(f"max_days: uses day {max_day} > {constraints['max_days']}")
    else:
        satisfied.append("max_days")

    allowed = set(constraints.get("allowed_resources", []))
    bad_res = sorted({s["uses"] for s in steps} - allowed)
    if bad_res:
        violations.append(f"allowed_resources: uses disallowed {bad_res}")
    else:
        satisfied.append("allowed_resources")

    stated_ok = stated_total == total
    if not stated_ok:
        violations.append(f"consistency: stated total {stated_total} != computed {total}")

    # step numbering 1..n
    idxs = [s["idx"] for s in steps]
    if idxs != list(range(1, len(steps) + 1)):
        violations.append("format: step numbering must be 1..n")

    n = len(constraints.get("must_include", [])) or 1
    coverage = max(0.0, 1 - len(missing) / n)

    score = (0.35 * (len(satisfied) / 6)
             + 0.20 * (1.0 if not any(v.startswith("format") for v in violations) else 0.0)
             + 0.20 * (1.0 if stated_ok else 0.0)
             + 0.15 * coverage
             + 0.10 * (1.0 if 2 <= len(steps) <= 20 else 0.3))
    return {"parsed": True, "violations": violations, "satisfied": satisfied,
            "score": round(score, 4), "total_cost": total}


# ------------------------------------------------------------------ GRPO reward
def plan_reward(prompts, completions, constraints=None, **kwargs):
    """TRL GRPOTrainer reward callable for the PLAN domain.

    `constraints` is a per-sample list (extra dataset column passed as kwarg).
    """
    if constraints is None:
        constraints = [{}] * len(completions)
    rewards = []
    for comp, cons in zip(completions, constraints):
        text = comp if isinstance(comp, str) else "".join(
            m.get("content", "") for m in comp)
        rewards.append(check_plan(text, cons or {})["score"])
    return rewards


HACKING = {
    "risk": "Model writes a huge plan with cheap steps to satisfy budget, or repeats "
            "required actions many times.",
    "prevention": "Step-count sanity window (2..20), exact format regex, must_not_include "
                  "check, ordering completeness check, stated-vs-computed total consistency.",
    "test": "rewards/test_rewards.py::test_plan_hacking",
}
