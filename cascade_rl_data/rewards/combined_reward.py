# -*- coding: utf-8 -*-
"""
Combined reward for mixed-domain GRPO training.

R_total = sum_d w_d * R_d  (each example has exactly one active domain)

Weighting strategies (select via set_strategy / COMBINED_STRATEGIES):
  A balanced       — equal-ish weights, baseline ablation
  B regression     — upweights PLAN / RAG / TOOL (SFT regressions:
                     PLAN constraint sat. 50%->37.5%, RAG faithfulness
                     100%->80%, TOOL accuracy 16.7%->8.3%)
  C preservation   — upweights ALGO/CODING to protect SFT wins
                     (ALGO 7.7->38.5 Pass@1, CODING exec 25->100%)
  D adaptive       — w_d proportional to the current validation gap
                     (target - current); update after each eval round

NOTE on TRL: GRPOTrainer multiplies each reward function output by its
`reward_weights` entry when you pass a LIST of reward funcs. To keep full
control we instead expose a single `combined_reward` callable that dispatches
on the dataset column `domain`, and recommend `loss_type="dr_grpo"`,
`scale_rewards=False` (Dr. GRPO) to avoid difficulty-bias.
"""
from __future__ import annotations

from .algo_reward import algo_reward
from .coding_reward import coding_reward
from .plan_reward import plan_reward
from .rag_reward import rag_reward
from .tool_reward import tool_reward

DOMAIN_REWARDS = {
    "ALGO": algo_reward,
    "CODING": coding_reward,
    "PLAN": plan_reward,
    "RAG": rag_reward,
    "TOOL": tool_reward,
}

COMBINED_STRATEGIES = {
    "A_balanced":       {"ALGO": 0.25, "CODING": 0.25, "PLAN": 0.20,
                         "RAG": 0.15, "TOOL": 0.15},
    "B_regression":     {"ALGO": 0.15, "CODING": 0.15, "PLAN": 0.30,
                         "RAG": 0.20, "TOOL": 0.20},
    "C_preservation":   {"ALGO": 0.30, "CODING": 0.30, "PLAN": 0.15,
                         "RAG": 0.15, "TOOL": 0.10},
    # D_adaptive is built dynamically by adaptive_weights() from eval deltas
}


def adaptive_weights(eval_current: dict, eval_target: dict, floor: float = 0.10) -> dict:
    """Strategy D: weight_i proportional to max(0, target_i - current_i).

    eval_current/eval_target: {"ALGO": pass@1, "CODING": exec_success,
    "PLAN": constraint_sat, "RAG": faithfulness, "TOOL": accuracy} in [0,1].
    """
    gaps = {d: max(0.0, eval_target.get(d, 0) - eval_current.get(d, 0))
            for d in DOMAIN_REWARDS}
    total = sum(gaps.values()) or 1.0
    w = {d: max(floor, g / total) for d, g in gaps.items()}
    z = sum(w.values())
    return {d: round(v / z, 4) for d, v in w.items()}


CURRENT_STRATEGY = "B_regression"


def set_strategy(name: str):
    global CURRENT_STRATEGY
    assert name in COMBINED_STRATEGIES, f"unknown strategy {name}"
    CURRENT_STRATEGY = name


def combined_reward(prompts, completions, domain=None, **kwargs):
    """TRL-compatible single reward callable dispatching on `domain` column.

    GRPOTrainer forwards every extra dataset column as a kwarg list; we slice
    out the per-sample value and call the domain reward on a single example.
    """
    domain = domain or ["ALGO"] * len(completions)
    weights = COMBINED_STRATEGIES[CURRENT_STRATEGY]
    rewards = []
    for i, (comp, dom) in enumerate(zip(completions, domain)):
        fn = DOMAIN_REWARDS.get(dom)
        if fn is None:
            rewards.append(0.0)
            continue
        sliced = {k: (v[i] if isinstance(v, list) and len(v) == len(completions) else v)
                  for k, v in kwargs.items()}
        r = fn([None], [comp], **sliced)[0]
        rewards.append(weights.get(dom, 0.2) * r)
    return rewards
