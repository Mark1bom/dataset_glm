# -*- coding: utf-8 -*-
"""Shared helpers for reward wrappers.

`broadcast` fixes a latent v1 bug: when a domain reward is called for a SINGLE
example with scalar/dict kwargs (e.g. env={...}, constraints={...},
context="..."), naive `zip(completions, context)` iterates CHARACTERS of the
string or KEYS of the dict, silently scoring against garbage. GRPOTrainer
always passes lists, but single-example callers (combined_reward dispatch,
DPO candidate scoring) pass scalars — they must be broadcast.

Container params (tools, tests, accepted_answers, expected_sequence...) hold a
LIST per completion, so a bare ["a", "b"] is ONE example's payload, while a
list-of-lists/tuples is n payloads.
"""
from __future__ import annotations


def broadcast(value, n: int, default=None) -> list:
    """Return a per-completion list of length n."""
    if value is None:
        return [default] * n
    if isinstance(value, (list, tuple)):
        if not value:
            return [default] * n
        if isinstance(value[0], (list, tuple)):     # n per-completion payloads
            if len(value) == n:
                return list(value)
            raise ValueError(f"expected {n} per-completion payloads, got {len(value)}")
        return [value] * n                          # single example's payload
    return [value] * n                              # scalar/dict/str
