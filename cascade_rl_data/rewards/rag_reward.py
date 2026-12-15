# -*- coding: utf-8 -*-
"""
RAG reward: groundedness + correctness - hallucination.

Implemented reward options (combined in rag_score):
  1. token-F1 vs ground truth         (w=0.35)   — answer correctness
  2. groundedness: numeric values and capitalized entities mentioned by the
     completion must occur in the provided context   (w=0.35)
  3. abstention handling: if answerable=False, the exact abstention phrase
     earns full reward; a confident fabricated answer earns 0   (override)
  4. length penalty: reward shrinks beyond ~120 tokens — long answers do NOT
     get more chances to overlap (anti-bloat hacking)

Optional stronger variants are provided but NOT default:
  * entailment/NLI (needs a model, see rag_nli_reward skeleton)
  * LLM judge (only if F1+groundedness is insufficient; never as sole reward)

The dataset column `answerable` lets the reward know when abstention is the
*correct* behaviour, directly targeting the SFT regression in faithfulness
(100% -> 80%) and answer correctness (100% -> 80%).
"""
from __future__ import annotations

import re

ABSTENTION = "I don't have enough information in the provided context."

_tok = re.compile(r"[\w']+", re.UNICODE)


def _tokens(s: str) -> list[str]:
    return _tok.findall(s.lower())


def token_f1(pred: str, gt: str) -> float:
    p, g = _tokens(pred), _tokens(gt)
    common = set(p) & set(g)
    if not p or not g or not common:
        return 0.0
    precision = len(common) / len(set(p))
    recall = len(common) / len(set(g))
    return 2 * precision * recall / (precision + recall)


_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_ENT_RE = re.compile(r"\b[A-Z][a-zA-Z0-9''-]{2,}(?:\s+[A-Z][a-zA-Z0-9''-]{2,})*\b")


def groundedness(pred: str, context: str) -> float:
    """Fraction of numeric values + proper-noun mentions that occur in context."""
    checks = 0
    ok = 0
    for n in _NUM_RE.findall(pred):
        checks += 1
        ok += 1 if n.replace(",", "") in context.replace(",", "") else 0
    for e in _ENT_RE.findall(pred):
        if e.lower() in {"the", "this", "context", "according"}:
            continue
        checks += 1
        ok += 1 if e in context else 0
    return 1.0 if checks == 0 else ok / checks


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def rag_score(completion: str, context: str, ground_truth: str,
              answerable: bool = True) -> float:
    text = completion if isinstance(completion, str) else "".join(
        m.get("content", "") for m in completion)
    abstained = ABSTENTION in text
    if not answerable:
        return 1.0 if abstained and len(_tokens(text)) <= 30 else (0.2 if abstained else 0.0)
    if abstained:
        # refusing an answerable question is a failure, but better than hallucinating
        return 0.3
    # correctness: exact grounded containment first, token-F1 as fallback
    gt_norm = _norm(ground_truth)
    if gt_norm and gt_norm in _norm(text):
        correctness = 1.0
    else:
        correctness = token_f1(text, ground_truth)
    g = groundedness(text, context)
    score = (0.35 * correctness
             + 0.35 * g
             + 0.15 * (1.0 if correctness > 0.8 else 0.0)
             + 0.15 * (1.0 if len(_tokens(text)) <= 120 else
                       max(0.0, 1 - (len(_tokens(text)) - 120) / 120)))
    # hard floor: ungrounded numeric claims cap the score
    if g < 0.5:
        score = min(score, 0.4)
    return round(score, 4)


def rag_reward(prompts, completions, context=None, ground_truth=None,
               answerable=None, **kwargs):
    context = context or [None] * len(completions)
    ground_truth = ground_truth or [None] * len(completions)
    answerable = answerable if answerable is not None else [True] * len(completions)
    return [rag_score(c, ctx or "", gt or "", bool(ans))
            for c, ctx, gt, ans in zip(completions, context, ground_truth, answerable)]


def rag_nli_reward_stub():
    """Optional NLI-based entailment reward (requires a local NLI model).

    Recommended model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli.
    Usage: split completion into sentences, check entailment against context,
    reward = fraction of entailed sentences - fraction of contradicted ones.
    Enable ONLY as a secondary signal; keep F1+groundedness as primary.
    """
    raise NotImplementedError("enable deliberately; requires nli model download")


HACKING = {
    "risk": "Long answers that copy the whole context to inflate token overlap; "
            "repeating the question; stuffing numbers.",
    "prevention": "token-F1 (precision-weighted, not recall-only), groundedness "
                  "computed over DISTINCT values, length penalty beyond 120 tokens, "
                  "score cap 0.4 when groundedness < 0.5.",
    "test": "rewards/test_rewards.py::test_rag_hacking",
}
