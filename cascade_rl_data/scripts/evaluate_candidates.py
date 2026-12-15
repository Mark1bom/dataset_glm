#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Score candidate completions against GRPO tasks with the domain rewards.

Used by:
  * generate_dpo.py --mode sft_candidates (candidate scoring + pair selection)
  * manual inspection of SFT-model behaviour on the task pools

Input:
  --tasks    JSONL with GRPO-schema tasks (prompt/domain/tests/context/...)
  --candidates JSONL rows: {"task_id": "...", "completion": "<text>"}
             (several rows per task_id = several candidates)
Output:
  --out JSONL rows: {"task_id", "score", "domain", "detail"}

Usage:
  python scripts/evaluate_candidates.py \
      --tasks datasets/grpo/grpo_algo.jsonl \
      --candidates candidates.jsonl --out scores.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rewards import (algo_reward, coding_reward, plan_reward, rag_reward,  # noqa: E402
                     tool_reward)

DISPATCH = {"ALGO": algo_reward, "CODING": coding_reward, "PLAN": plan_reward,
            "RAG": rag_reward, "TOOL": tool_reward}


def score_pair(task: dict, completion: str) -> tuple[float, dict]:
    """Score one completion on one task. Returns (score, detail)."""
    fn = DISPATCH[task["domain"]]
    # build single-sample kwargs from task columns
    kwargs = {}
    for col in ("ground_truth", "tests", "hidden_tests", "constraints", "context",
                "answerable", "tools", "env", "expected_args", "starter_code"):
        if col in task:
            kwargs[col] = task[col]
    # per-reward callable signature normalisation
    if task["domain"] == "ALGO" and "solution" in task:
        kwargs.setdefault("solution", task["solution"])
    if task["domain"] == "CODING":
        kwargs["ground_truth"] = task.get("ground_truth") or "solve"  # function name
    score = fn([task["prompt"]], [completion], **kwargs)[0]
    return float(score), kwargs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = {}
    for line in open(args.tasks, encoding="utf-8"):
        if line.strip():
            t = json.loads(line)
            tasks[t["id"]] = t
    rows_out = []
    for line in open(args.candidates, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        t = tasks[row["task_id"]]
        score, _ = score_pair(t, row["completion"])
        rows_out.append({"task_id": row["task_id"], "domain": t["domain"],
                         "score": round(score, 4)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"scored {len(rows_out)} candidates -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
