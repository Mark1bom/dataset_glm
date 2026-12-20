#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the ~200-example SMOKE DPO dataset (pipeline validation only).

PURPOSE
-------
This dataset exists ONLY to validate the DPO training pipeline end-to-end
(data loading, chat template, LoRA/QLoRA, TRL DPOTrainer, checkpointing,
held-out eval wiring) BEFORE committing GPU-hours to the production run.
It is NOT production training data and results on it must not be reported
as benchmark results.

SOURCES
-------
synthetic (default; runs without GPU)
    Pairs come from scripts/generators/*. chosen is the verified-correct
    response, rejected contains exactly ONE documented error
    (meta.error_type + meta.evidence). CODING pairs are execution-verified
    in a sandboxed subprocess (chosen passes all tests, rejected fails at
    least one). Every row is marked:
        meta.method   = "synthetic"
        meta.purpose  = "pipeline_smoke_only"

sft_candidates (needs GPU; the PRODUCTION recipe)
    Identical logic to `generate_dpo.py --mode sft_candidates`, but over the
    smoke task pool. Use this if you want the smoke set to mirror real SFT
    failure modes. Rows are then marked meta.method="sft_candidates".

OUTPUT
------
  datasets/smoke/dpo_train.jsonl
  datasets/smoke/dpo_validation.jsonl
  datasets/smoke/split_report.json

Usage:
  python scripts/build_smoke_dpo.py                    # synthetic, offline
  python scripts/build_smoke_dpo.py --val-fraction 0.08
  python scripts/build_smoke_dpo.py --source sft_candidates \
      --tasks datasets/smoke/smoke_tasks_all.jsonl --model <SFT ckpt>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import content_hash, prompt_of, write_jsonl  # noqa: E402

# ~200 total after CODING execution-verification attrition.
SMOKE_COUNTS = {"ALGO": 42, "CODING": 48, "PLAN": 40, "RAG": 40, "TOOL": 40}


def stable_bucket(id_: str, frac: float) -> float:
    """Same deterministic bucketing as scripts/split_dataset.py."""
    h = int(hashlib.sha256(id_.encode()).hexdigest()[:12], 16)
    return (h % 100000) / 100000.0


def mark(row: dict, method: str) -> dict:
    row["id"] = row["id"].replace("dpo-", "dpo-smoke-", 1)
    row["meta"]["method"] = method
    row["meta"]["purpose"] = "pipeline_smoke_only"
    return row


def build_synthetic_rows() -> list:
    """Reuse the verified synthetic pair builder from generate_dpo.py."""
    from scripts.generate_dpo import build_synthetic

    rows = []
    for domain, n in SMOKE_COUNTS.items():
        t0 = time.time()
        tasks = build_synthetic(domain, n)
        for i, t in enumerate(tasks):
            rows.append(mark(t.dpo(i), "synthetic"))
        print(f"  {domain}: {len(tasks)} pairs ({time.time() - t0:.0f}s)")
    return rows


def build_sft_candidate_rows(args) -> list:
    """Production recipe over the smoke task pool (needs GPU)."""
    from scripts.generate_dpo import sft_candidates_to_rows

    return sft_candidates_to_rows(
        tasks_path=args.tasks, model=args.model, k=args.k,
        temperature=args.temperature, top_p=args.top_p,
        seed=args.seed, min_gap=args.min_gap,
        max_new_tokens=args.max_new_tokens, max_seq_length=args.max_seq_length,
        max_tasks=args.max_tasks, purpose="pipeline_smoke_only")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "sft_candidates"],
                    default="synthetic")
    ap.add_argument("--out", default="datasets/smoke")
    ap.add_argument("--val-fraction", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    # sft_candidates options
    ap.add_argument("--tasks", default="datasets/smoke/smoke_tasks_all.jsonl")
    ap.add_argument("--model", default="LadiesMan69/qwen3-4b-sft-cascadeRL")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--min-gap", type=float, default=0.15)
    ap.add_argument("--max-tasks", type=int, default=100000)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    args = ap.parse_args()

    if args.source == "sft_candidates":
        rows = build_sft_candidate_rows(args)
        method = "sft_candidates"
    else:
        rows = build_synthetic_rows()
        method = "synthetic"

    # global prompt-duplication guard across domains
    seen, deduped = set(), []
    for r in rows:
        h = content_hash(prompt_of(r))
        if h in seen:
            continue
        seen.add(h)
        deduped.append(r)
    dropped_dup = len(rows) - len(deduped)
    rows = deduped

    # stratified deterministic split by (domain, difficulty)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["domain"], r.get("difficulty", "n/a"))].append(r)
    train, val = [], []
    for key in sorted(groups):
        for r in groups[key]:
            (val if stable_bucket(r["id"], args.val_fraction) < args.val_fraction
             else train).append(r)

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "dpo_train.jsonl", train)
    write_jsonl(out_dir / "dpo_validation.jsonl", val)

    cnt = defaultdict(int)
    for r in train:
        cnt[r["domain"]] += 1
    report = {
        "source": method,
        "purpose": "pipeline_smoke_only",
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "requested": SMOKE_COUNTS,
        "train": len(train),
        "validation": len(val),
        "duplicates_dropped": dropped_dup,
        "by_domain_train": dict(cnt),
        "train_file": "datasets/smoke/dpo_train.jsonl",
        "validation_file": "datasets/smoke/dpo_validation.jsonl",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": ("SMOKE ONLY - pipeline validation, not production data. "
                 "Production DPO data MUST be built with "
                 "generate_dpo.py --mode sft_candidates on the SFT checkpoint."),
    }
    with open(out_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
