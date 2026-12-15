# -*- coding: utf-8 -*-
"""
Shared utilities and SCHEMA DEFINITIONS for the Cascade RL dataset pipeline.

Domain codes: ALGO | CODING | PLAN | RAG | TOOL

---------------------------------------------------------------
GRPO example schema (jsonl, one object per line):
---------------------------------------------------------------
{
  "id":          "grpo-algo-000123",       # unique task id
  "prompt":      [ {"role":"system","content":...}, {"role":"user","content":...} ],
                                            # TRL conversational prompt (GRPOTrainer format)
  "domain":      "ALGO",                    # one of DOMAINS
  "task_type":   "modular_pow",             # generator family
  "difficulty":  "easy|medium|hard",
  "seed":        42042,                     # reproducibility
  "ground_truth": "17",                     # ALGO / RAG (final answer or abstention marker)
  "solution":    "...",                     # optional reference solution / reasoning
  "tests":       [...],                     # CODING: visible tests  [{fn,args,kwargs,expected}]
  "hidden_tests":[...],                     # CODING: reward-only tests (never shown to model)
  "starter_code":"...",                     # CODING: signature stub shown to the model
  "constraints": {...},                     # PLAN: machine-checkable constraint object
  "context":     "...",                     # RAG: provided context (source of truth)
  "answerable":  true,                      # RAG: false => correct behaviour is abstention
  "tools":       [...],                     # TOOL: JSON-schema subset of available tools
  "env":         {...},                     # TOOL: environment state used by the simulator
  "meta": {...}                             # free-form (answer_format, notes, ...)
}

Reward logic lives in rewards/*.py — NEVER in the dataset.

---------------------------------------------------------------
DPO example schema (jsonl, TRL conversational preference format):
---------------------------------------------------------------
{
  "id":       "dpo-algo-000123",
  "prompt":   [ {"role":"system","content":...}, {"role":"user","content":...} ],
  "chosen":   [ {"role":"assistant","content": "..."} ],
  "rejected": [ {"role":"assistant","content": "..."} ],
  "domain":   "ALGO",
  "task_type":"modular_pow",
  "difficulty":"medium",
  "seed":     42042,
  "meta": {
     "ground_truth": "...",          # evidence used for the preference decision
     "error_type":   "off_by_one",   # documented, verified error in `rejected`
     "evidence": {...},              # machine checks that justify chosen > rejected
     "chosen_checks":   {...},       # e.g. {"answer_correct": true}
     "rejected_checks": {...},       # e.g. {"answer_correct": false, "tests_passed": 5}
  }
}
The chosen/rejected decision is ALWAYS evidence-based (execution, constraint checker,
fact containment, schema validation) — never "model A looked better".
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

SEED = 42
DOMAINS = ["ALGO", "CODING", "PLAN", "RAG", "TOOL"]

# Disjoint seed ranges per purpose -> no accidental train/eval task collisions.
EVAL_SEED_BASE = 9_000_000          # evaluation-only tasks
TRAIN_SEED_BASE = 100_000           # training-only tasks
# Ranges must never overlap; deduplicate_dataset.py double-checks anyway.

ABSTENTION = "I don't have enough information in the provided context."

SYSTEM_HINTS = {
    "ALGO": (
        "You are a careful algorithmic problem solver. Reason step by step, then "
        "give the final numeric answer on the last line wrapped in \\boxed{...}."
    ),
    "CODING": (
        "You are an expert Python programmer. Answer with a single ```python code "
        "block implementing the requested function. Do not modify the given signature."
    ),
    "PLAN": (
        "You are a rigorous planner. Output a plan in exactly this format:\n"
        "Plan:\n1. <action> | uses: <comma-separated resources or 'none'> | cost: <int> | day: <int>\n"
        "2. ...\nTotal cost: <int>\nEvery stated constraint must be respected."
    ),
    "RAG": (
        "You answer strictly from the provided context. If the context does not "
        "contain the answer, reply exactly: \"" + ABSTENTION + "\""
    ),
    "TOOL": (
        "You may call tools. Reply with exactly one tool call in a ```json block: "
        '{"name": "<tool>", "arguments": {...}}. If no tool is needed, reply with '
        "```json\n{\"name\": null, \"arguments\": {}}\n``` and then answer directly."
    ),
}


@dataclass
class Task:
    """A generated seed task; rendered either as GRPO example or DPO base."""
    domain: str
    task_type: str
    difficulty: str
    seed: int
    user_prompt: str
    ground_truth: str = ""
    solution: str = ""          # reference solution / reference reasoning
    tests: list | None = None
    hidden_tests: list | None = None
    starter_code: str = ""
    fn_name: str = ""
    constraints: dict | None = None
    context: str = ""
    answerable: bool = True
    tools: list | None = None
    env: dict | None = None
    expected_tool: str | None = None
    expected_args: dict | None = None
    # for DPO construction
    chosen_response: str = ""
    error_type: str = ""
    rejected_response: str = ""
    evidence: dict | None = None

    def grpo(self, idx: int) -> dict:
        d = {
            "id": f"grpo-{self.domain.lower()}-{idx:06d}",
            "prompt": [
                {"role": "system", "content": SYSTEM_HINTS[self.domain]},
                {"role": "user", "content": self.user_prompt},
            ],
            "domain": self.domain,
            "task_type": self.task_type,
            "difficulty": self.difficulty,
            "seed": self.seed,
        }
        if self.domain == "ALGO":
            d["ground_truth"] = self.ground_truth
            d["solution"] = self.solution
        elif self.domain == "CODING":
            d["ground_truth"] = self.fn_name
            d["starter_code"] = self.starter_code
            d["tests"] = self.tests or []
            d["hidden_tests"] = self.hidden_tests or []
        elif self.domain == "PLAN":
            d["constraints"] = self.constraints or {}
            d["solution"] = self.solution
        elif self.domain == "RAG":
            d["context"] = self.context
            d["ground_truth"] = self.ground_truth
            d["answerable"] = self.answerable
        elif self.domain == "TOOL":
            d["tools"] = self.tools or []
            d["env"] = self.env or {}
            d["ground_truth"] = self.expected_tool or "none"
            d["expected_args"] = self.expected_args or {}
        d["meta"] = {"answer_format": self.domain_answer_format()}
        return d

    def dpo(self, idx: int) -> dict:
        assert self.chosen_response and self.rejected_response, "DPO task needs both responses"
        return {
            "id": f"dpo-{self.domain.lower()}-{idx:06d}",
            "prompt": [
                {"role": "system", "content": SYSTEM_HINTS[self.domain]},
                {"role": "user", "content": self.user_prompt},
            ],
            "chosen": [{"role": "assistant", "content": self.chosen_response}],
            "rejected": [{"role": "assistant", "content": self.rejected_response}],
            "domain": self.domain,
            "task_type": self.task_type,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "meta": {
                "ground_truth": self.ground_truth,
                "error_type": self.error_type,
                "evidence": self.evidence or {},
                "chosen_len_tokens": approx_tokens(self.chosen_response),
                "rejected_len_tokens": approx_tokens(self.rejected_response),
            },
        }

    def domain_answer_format(self) -> str:
        return {
            "ALGO": "\\boxed{answer}",
            "CODING": "```python ... ```",
            "PLAN": "numbered steps + 'Total cost:'",
            "RAG": "short grounded paragraph / exact abstention phrase",
            "TOOL": "```json {\"name\":..., \"arguments\": {...}} ```",
        }[self.domain]


def approx_tokens(s: str) -> int:
    return max(1, round(len(s) / 3.6))


# ---------------------------------------------------------------- text utils
_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s]")


def normalize_text(s: str) -> str:
    """Lowercase, strip accents/punct/collapse whitespace — for hashing & dedup."""
    s = unicodedata.normalize("NFKD", s)
    s = _punct.sub(" ", s.lower())
    return _ws.sub(" ", s).strip()


def content_hash(s: str) -> str:
    return hashlib.sha1(normalize_text(s).encode()).hexdigest()[:16]


def prompt_of(ex: dict) -> str:
    """Concatenated prompt text for dedup / analysis (works for message lists)."""
    p = ex.get("prompt")
    if isinstance(p, str):
        return p
    return "\n".join(m.get("content", "") for m in p)


def completion_of(ex: dict, key: str) -> str:
    c = ex[key]
    if isinstance(c, str):
        return c
    return "\n".join(m.get("content", "") for m in c)


def word_shingles(s: str, k: int = 5) -> set[str]:
    w = normalize_text(s).split()
    if len(w) < k:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


# ---------------------------------------------------------------- IO
def write_jsonl(path: Path | str, rows: list[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def read_jsonl(path: Path | str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rng_for(domain: str, purpose: str, i: int, salt: str = "") -> random.Random:
    """Deterministic, non-overlapping RNG per (domain, purpose, index)."""
    return random.Random(f"{SEED}:{domain}:{purpose}:{i}:{salt}")
