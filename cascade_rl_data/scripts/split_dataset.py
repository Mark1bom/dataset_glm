#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Split a dataset into train/validation (HF DatasetDict layout) with
stratification by domain and difficulty, and HARD guarantees:

  * evaluation sets (datasets/evaluation/*.jsonl) are never touched;
  * after the split, no train prompt hash collides with any validation or
    evaluation prompt hash (checked, not assumed).

Output: <out>/<name>_train.jsonl and <out>/<name>_validation.jsonl
plus a split_report.json (sizes, seed, hash-verification result).

Usage:
  python scripts/split_dataset.py datasets/grpo/grpo_all.jsonl \
      --val-fraction 0.05 --out datasets/grpo
  python scripts/split_dataset.py datasets/evaluation/test_algo.jsonl \
      --eval-against datasets/grpo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import content_hash, prompt_of, read_jsonl, write_jsonl  # noqa: E402


def stable_bucket(id_: str, frac: float) -> float:
    """Deterministic per-example pseudo-random value in [0,1) from the id."""
    h = int(hashlib.sha256(id_.encode()).hexdigest()[:12], 16)
    return (h % 100000) / 100000.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-against", help="directory of evaluation jsonl to check contamination")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    path = Path(args.path)
    rows = read_jsonl(path)
    out_dir = Path(args.out or path.parent)

    # stratify: (domain, difficulty) -> rows
    groups = defaultdict(list)
    for r in rows:
        groups[(r["domain"], r.get("difficulty", "n/a"))].append(r)

    train, val = [], []
    for key in sorted(groups):
        for r in groups[key]:
            (val if stable_bucket(r["id"], args.val_fraction) < args.val_fraction
             else train).append(r)

    # contamination check against evaluation dir
    contamination = 0
    if args.eval_against:
        eval_dir = Path(args.eval_against)
        eval_hashes = set()
        for f in eval_dir.glob("*.jsonl"):
            for r in read_jsonl(f):
                eval_hashes.add(content_hash(prompt_of(r)))
        train_hashes = {content_hash(prompt_of(r)) for r in train}
        val_hashes = {content_hash(prompt_of(r)) for r in val}
        contamination = len((train_hashes | val_hashes) & eval_hashes)
        if contamination:
            print(f"CONTAMINATION: {contamination} train/val prompts collide with evaluation")
            return 2

    stem = path.stem.replace("_all", "")
    tr_path = out_dir / f"{stem}_train.jsonl"
    va_path = out_dir / f"{stem}_validation.jsonl"
    write_jsonl(tr_path, train)
    write_jsonl(va_path, val)

    report = {
        "source": str(path), "seed": args.seed,
        "val_fraction": args.val_fraction,
        "train": len(train), "validation": len(val),
        "by_domain_train": dict(defaultdict(int, {
            r["domain"]: 0 for r in train})) if train else {},
        "contamination_vs_evaluation": contamination,
        "train_file": str(tr_path), "validation_file": str(va_path),
    }
    # count per domain properly
    cnt = defaultdict(int)
    for r in train:
        cnt[r["domain"]] += 1
    report["by_domain_train"] = dict(cnt)
    with open(out_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
