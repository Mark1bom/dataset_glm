# -*- coding: utf-8 -*-
"""
PLAN seed-task generator.

Scenario templates produce a pool of candidate actions (name, cost, resource,
duration). Constraints are explicit and machine-checkable:

constraints = {
  "must_include":     [action, ...],        # each must appear as a step
  "must_not_include": [action, ...],        # none may appear
  "ordering":         [[before, after]],    # 'before' step must come earlier
  "budget":           int,                  # Total cost must be <= budget
  "max_days":         int,                  # every step's day <= max_days
  "allowed_resources":[str, ...]            # or 'none'
}

The `chosen` plan is CONSTRUCTED to satisfy every constraint and is verified
with rewards.plan_reward.check_plan(). The `rejected` plan is a perturbation
of the chosen one that violates 1-3 constraints *subtly* (just over budget,
a swapped ordering pair, a disallowed resource) and is verified to actually
violate them — evidence-based, not random.
"""
from __future__ import annotations

import itertools
import random
from .common import Task, rng_for

# checker is implemented in rewards/plan_reward.py
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from rewards.plan_reward import check_plan  # noqa: E402


def _fmt_plan(steps):
    lines = ["Plan:"]
    total = 0
    for i, (name, res, cost, day) in enumerate(steps, 1):
        lines.append(f"{i}. {name} | uses: {res} | cost: {cost} | day: {day}")
        total += cost
    lines.append(f"Total cost: {total}")
    return "\n".join(lines)


SCENARIOS = {
    "trip": {
        "actions": [("Check in at hotel", 90, "none"), ("Visit Old Town museum", 12, "tram"),
                    ("Harbour boat tour", 25, "tram"), ("Hike to viewpoint", 0, "none"),
                    ("Food market tasting", 18, "none"), ("Bike rental city loop", 10, "bike"),
                    ("Evening concert", 30, "none"), ("Day trip to vineyards", 45, "car"),
                    ("Spa afternoon", 35, "none"), ("Photography walk", 0, "none"),
                    ("Cooking class", 40, "none"), ("Airport transfer", 20, "car")],
        "intro": "Plan a {n}-day city trip for one person with the following options and rules.",
    },
    "project": {
        "actions": [("Write spec draft", 0, "dev"), ("Design API schema", 0, "dev"),
                    ("Set up CI pipeline", 0, "devops"), ("Implement auth module", 0, "dev"),
                    ("Write unit tests", 0, "qa"), ("Load testing", 0, "devops"),
                    ("Security review", 0, "sec"), ("Draft user docs", 0, "writer"),
                    ("Staging deploy", 0, "devops"), ("Beta feedback round", 0, "pm"),
                    ("Bug triage session", 0, "qa"), ("Launch announcement", 0, "pm")],
        "intro": "Schedule the remaining launch tasks across work streams under these rules.",
    },
    "event": {
        "actions": [("Book catering", 240, "none"), ("Send invitations", 0, "none"),
                    ("Rent sound system", 120, "van"), ("Arrange flower decor", 80, "none"),
                    ("Hire photographer", 150, "none"), ("Set up registration desk", 0, "none"),
                    ("Order birthday cake", 60, "van"), ("Plan seating chart", 0, "none"),
                    ("Book venue cleaning", 70, "none"), ("Prepare welcome drinks", 45, "none"),
                    ("Print name badges", 15, "none"), ("Book taxi for guest of honour", 35, "van")],
        "intro": "Organise a birthday party with a strict checklist. Options and rules:",
    },
    "moving": {
        "actions": [("Pack kitchen boxes", 0, "none"), ("Disassemble wardrobe", 0, "none"),
                    ("Rent moving van", 60, "van"), ("Move heavy furniture", 0, "van"),
                    ("Deep clean old flat", 50, "none"), ("Transfer utilities", 0, "none"),
                    ("Label boxes by room", 0, "none"), ("Book elevator slot", 0, "none"),
                    ("Move book boxes", 0, "van"), ("Install shelves in new flat", 25, "none"),
                    ("Register new address", 0, "none"), ("Return van", 0, "van")],
        "intro": "Plan a one-bedroom flat move. Options and rules:",
    },
}


def _make_scenario(rng, scen_name):
    sc = SCENARIOS[scen_name]
    actions = list(sc["actions"])
    rng.shuffle(actions)
    k = rng.randint(6, 8)
    pool = actions[:k]
    # costs for project scenario are all 0 — give them dummy costs via budget trick:
    # treat project tasks with effort cost 0 and rely on ordering/day constraints.
    # must_include: 2-3, must_not_include: 1-2, ordering: 1-2 pairs, budget, max_days
    must_n = rng.randint(2, min(3, k - 1))
    must = pool[:must_n]
    rest = pool[must_n:]
    forbidden = rng.sample(rest, rng.randint(1, 2))
    optional = [a for a in rest if a not in forbidden]
    ordering = []
    if must_n >= 2:
        ordering.append([must[0][0], must[1][0]])
    if len(must) >= 3 and rng.random() < 0.6:
        ordering.append([must[1][0], must[2][0]])
    total_cost = sum(a[1] for a in must) + sum(a[1] for a in optional[:2])
    budget = total_cost + rng.randint(0, 30)
    max_days = rng.randint(max(2, must_n), must_n + 2)
    res_all = sorted({a[2] for a in pool} | {"none"})
    allowed = rng.sample(res_all, rng.randint(max(1, len(res_all) - 2), len(res_all)))
    if "none" not in allowed:
        allowed.append("none")
    constraints = {
        "must_include": [a[0] for a in must],
        "must_not_include": [a[0] for a in forbidden],
        "ordering": ordering,
        "budget": budget,
        "max_days": max_days,
        "allowed_resources": sorted(set(allowed)),
    }
    return must, optional, forbidden, constraints


def _solve(must, optional, constraints, rng):
    """Construct a plan satisfying all constraints (verified afterwards)."""
    # order must-include actions consistently with 'ordering' pairs
    # actions are 3-tuples: (name, cost, resource)
    ordered = list(must)
    for before, after in constraints["ordering"]:
        bi = next(i for i, a in enumerate(ordered) if a[0] == before)
        ai = next(i for i, a in enumerate(ordered) if a[0] == after)
        if bi > ai:
            ordered[bi], ordered[ai] = ordered[ai], ordered[bi]
    # optional fillers that keep the budget feasible
    budget = constraints["budget"]
    cost = sum(a[1] for a in ordered)
    fillers = []
    for a in rng.sample(optional, len(optional)):
        if cost + a[1] <= budget - rng.randint(0, 5) and len(fillers) < 2:
            fillers.append(a)
            cost += a[1]
    # interleave fillers but keep ordering pairs intact
    steps = ordered[:1] + fillers[:1] + ordered[1:2] + fillers[1:] + ordered[2:]
    steps = [s for s in steps if s]
    # resources: must be allowed
    plan_steps = []
    day = 1
    day_count = 0
    for name, c, res in steps:
        if res not in constraints["allowed_resources"]:
            res = "none"
        plan_steps.append((name, res, c, day))
        day_count += 1
        if day_count >= 2 and day < constraints["max_days"]:
            day += 1
            day_count = 0
    return _fmt_plan(plan_steps)


def _perturb(plan_text, must, optional, forbidden, constraints, rng):
    """Create a plausible-but-violating variant; return (text, bug_name)."""
    steps, total = _parse(plan_text)
    bug = rng.choice(["budget_breach", "order_violation", "forbidden_action",
                      "day_overrun", "total_mismatch"])
    if bug == "budget_breach":
        # bump one cost or add an expensive optional step so total just exceeds budget
        idx = rng.randrange(len(steps))
        name, res, c, day = steps[idx]
        need = constraints["budget"] - total + rng.randint(5, 15)
        steps[idx] = (name, res, c + need, day)
        total += need
        text = _rebuild(steps, total)
        return text, bug
    if bug == "order_violation" and constraints["ordering"]:
        before, after = constraints["ordering"][0]
        bi = next((i for i, s in enumerate(steps) if s[0] == before), None)
        ai = next((i for i, s in enumerate(steps) if s[0] == after), None)
        if bi is not None and ai is not None and abs(bi - ai) == 1:
            steps[bi], steps[ai] = steps[ai], steps[bi]
            text = _rebuild(steps, total)
            return text, bug
        bug = "forbidden_action"
    if bug == "forbidden_action":
        # swap a must step for a forbidden one, or use disallowed resource
        tgt = forbidden[0]
        idx = rng.randrange(len(steps))
        name, res, c, day = steps[idx]
        # find cost/resource of the forbidden action in the scenario pools
        # scenario actions are (name, cost, resource)
        cost_f, res_f = None, None
        for sc in SCENARIOS.values():
            for a in sc["actions"]:
                if a[0] == tgt:
                    cost_f, res_f = a[1], a[2]
        steps[idx] = (tgt, res_f if res_f in constraints["allowed_resources"] else res, cost_f or c, day)
        total = total - c + (cost_f or c)
        text = _rebuild(steps, total)
        return text, bug
    if bug == "day_overrun":
        idx = rng.randrange(len(steps))
        name, res, c, day = steps[idx]
        steps[idx] = (name, res, c, constraints["max_days"] + 1)
        text = _rebuild(steps, total)
        return text, bug
    if bug == "total_mismatch":
        text = _rebuild(steps, total + rng.randint(1, 9), total_override=total + rng.randint(1, 9))
        return text, bug
    # fallback
    return plan_text + "\n", "budget_breach"


def _parse(plan_text):
    steps, total = [], 0
    for line in plan_text.splitlines():
        line = line.strip()
        if line.startswith("Total cost:"):
            total = int(line.split(":")[1].strip())
        elif line and line[0].isdigit() and ". " in line:
            body = line.split(". ", 1)[1]
            name, rest = body.split(" | uses: ", 1)
            res, rest = rest.split(" | cost: ", 1)
            cost, day = rest.split(" | day: ")
            steps.append((name.strip(), res.strip(), int(cost), int(day)))
    return steps, total


def _rebuild(steps, total=None, total_override=None):
    lines = ["Plan:"]
    s = 0
    for i, (name, res, c, day) in enumerate(steps, 1):
        lines.append(f"{i}. {name} | uses: {res} | cost: {c} | day: {day}")
        s += c
    lines.append(f"Total cost: {total_override if total_override is not None else s}")
    return "\n".join(lines)


def generate(n: int, purpose: str) -> list[Task]:
    tasks = []
    scen_names = list(SCENARIOS)
    for i in range(n):
        rng = rng_for("PLAN", purpose, i)
        scen = scen_names[i % len(scen_names)]
        for attempt in range(12):
            must, optional, forbidden, cons = _make_scenario(rng, scen)
            chosen_text = _solve(must, optional, cons, rng)
            chk = check_plan(chosen_text, cons)
            if chk["parsed"] and not chk["violations"]:
                break
        if not (chk["parsed"] and not chk["violations"]):
            continue  # extremely rare; skip degenerate instance
        rejected_text, bug = _perturb(chosen_text, must, optional, forbidden, cons, rng)
        rchk = check_plan(rejected_text, cons)
        if not (rchk["parsed"] and rchk["violations"]):
            # guarantee evidence: force a subtle budget breach on the chosen plan
            steps, total = _parse(chosen_text)
            bump = cons["budget"] - total + rng.randint(3, 10)
            idx = rng.randrange(len(steps))
            name, res, c, day = steps[idx]
            steps[idx] = (name, res, c + bump, day)
            rejected_text = _rebuild(steps)
            bug = "budget_breach"
            rchk = check_plan(rejected_text, cons)
            if not (rchk["parsed"] and rchk["violations"]):
                continue
        cons_desc = (
            f"- Required activities (all must appear): {', '.join(cons['must_include'])}\n"
            f"- Forbidden activities (must NOT appear): {', '.join(cons['must_not_include'])}\n"
            + "".join(f"- {b} must be scheduled before {a}\n" for b, a in cons["ordering"])
            + f"- Total cost must not exceed {cons['budget']}.\n"
            f"- All activities must fit within day {cons['max_days']} (days are numbered from 1).\n"
            f"- Allowed resources: {', '.join(cons['allowed_resources'])}."
        )
        intro = SCENARIOS[scen]["intro"].format(n=cons["max_days"])
        available = "\n".join(f"  * {a[0]} (cost {a[1]}, resource: {a[2]})"
                              for a in dict.fromkeys(must + optional + forbidden))
        prompt = (f"{intro}\n\nAvailable activities:\n{available}\n\nConstraints:\n{cons_desc}\n\n"
                  f"Produce a feasible plan in the required format.")
        t = Task("PLAN", f"{scen}_planning", "medium", rng.randrange(10 ** 9),
                 user_prompt=prompt, constraints=cons, solution=chosen_text,
                 chosen_response=chosen_text, rejected_response=rejected_text,
                 error_type=bug,
                 evidence={"violations_in_rejected": rchk["violations"],
                           "chosen_violations": chk["violations"]})
        tasks.append(t)
    return tasks
