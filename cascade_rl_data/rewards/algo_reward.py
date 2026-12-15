# -*- coding: utf-8 -*-
"""
ALGO reward: exact/structured verification of the final answer.

Answer must appear in \\boxed{...}. Comparison is canonicalized:
numbers with thousand separators, trailing zeros, fractions a/b reduced,
"unreachable" keyword. Correct -> 1.0; boxed-but-wrong -> 0.05 (mild format
credit); no boxed answer -> 0.0. NO partial credit for long reasoning —
reasoning text is not verifiable, so it must not earn reward (anti-hacking).

extract_boxed() and canonical_answer() are also used by evaluate_candidates.py
and validate_dataset.py.
"""
from __future__ import annotations

import math
import re

BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract_boxed(text: str) -> str | None:
    matches = BOXED_RE.findall(text)
    return matches[-1].strip() if matches else None


def canonical_answer(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = s.replace(",", "").replace(" ", "").lower()
    # reduce simple fractions
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b:
            g = math.gcd(abs(a), b)
            return f"{a // g}/{b // g}"
    # normalize -0, trailing .0
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return f"{f:g}"
    except (ValueError, OverflowError):
        return s


def answers_match(pred: str, gt: str) -> bool:
    return canonical_answer(pred) == canonical_answer(gt)


def algo_score(completion: str, ground_truth: str) -> float:
    pred = extract_boxed(completion if isinstance(completion, str) else "".join(
        m.get("content", "") for m in completion))
    if pred is None:
        return 0.0
    return 1.0 if answers_match(pred, ground_truth) else 0.05


def algo_reward(prompts, completions, ground_truth=None, **kwargs):
    ground_truth = ground_truth or [None] * len(completions)
    return [algo_score(c, gt or "")
            for c, gt in zip(completions, ground_truth)]


HACKING = {
    "risk": "Emit many \\boxed{} candidates (only last is scored); imitate the "
            "answer distribution; verbose reasoning to dilute wrongness.",
    "prevention": "Only the LAST boxed answer is scored; wrong boxed answer gets "
                  "0.05, not partial credit; no reward for reasoning length; "
                  "canonicalization blocks formatting games (commas, units, spacing).",
    "test": "rewards/test_rewards.py::test_algo_hacking",
}
