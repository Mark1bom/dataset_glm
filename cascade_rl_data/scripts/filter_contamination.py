#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hard contamination filter: remove TRAIN rows that collide (exact or near-dup)
with the EVALUATION suite. Evaluation is immutable; training data is filtered.

Used by build_dataset.py between dedup and split:
  python scripts/filter_contamination.py datasets/grpo/grpo_all.jsonl \
      --against datasets/evaluation/test_all.jsonl --write
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import content_hash, prompt_of, read_jsonl, write_jsonl  # noqa: E402
from scripts.deduplicate_dataset import shingles, jaccard  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="training file to filter (rewritten with --write)")
    ap.add_argument("--against", required=True, help="evaluation file (immutable)")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    rows = read_jsonl(args.path)
    eval_rows = read_jsonl(args.against)

    eval_hashes = {content_hash(prompt_of(r)) for r in eval_rows}
    eval_shingles = [shingles(prompt_of(r)) for r in eval_rows]

    kept, dropped = [], []
    for r in rows:
        p = prompt_of(r)
        h = content_hash(p)
        reason = None
        if h in eval_hashes:
            reason = "exact_hash"
        else:
            s = shingles(p)
            for es in eval_shingles:
                if jaccard(s, es) >= args.threshold:
                    reason = f"near_dup_jaccard>={args.threshold}"
                    break
        if reason:
            dropped.append({"id": r.get("id"), "reason": reason})
        else:
            kept.append(r)

    print(f"{args.path}: {len(rows)} -> {len(kept)} kept, {len(dropped)} dropped "
          f"(contamination vs {args.against})")
    for d in dropped[:10]:
        print(f"  dropped {d}")
    if args.write:
        write_jsonl(args.path, kept)
        print(f"rewrote {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
