#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download the production datasets from the HF Dataset repo and write them
as local jsonl files at the exact paths referenced by configs/cascade_rl.yaml
(datasets/dpo/dpo_train.jsonl, datasets/dpo/dpo_validation.jsonl,
datasets/grpo/grpo_train.jsonl, datasets/grpo/grpo_validation.jsonl).

After this, `train_dpo.py --config configs/cascade_rl.yaml` works unchanged
and `python scripts/check_data.py` reports [OK] for every file.

The held-out evaluation suite is hosted in a SEPARATE repo (<repo>-eval) so
no trainer can ever pull it by accident; download it with:
  python scripts/download_hf.py --eval-only --repo <repo>

Usage:
  python scripts/download_hf.py --repo Mark1bom/qwen3-4b-cascade-rl-data
  python scripts/download_hf.py --repo <repo> --which dpo
  python scripts/download_hf.py --repo <repo> --eval-only
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

JOBS = {
    "dpo": ("dpo", "datasets/dpo", (("train", "dpo_train"), ("validation", "dpo_validation"))),
    "grpo": ("grpo", "datasets/grpo", (("train", "grpo_train"), ("validation", "grpo_validation"))),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--which", choices=["dpo", "grpo", "all"], default="all")
    ap.add_argument("--eval-only", action="store_true",
                    help="download only the held-out evaluation suite")
    args = ap.parse_args()

    from datasets import DatasetDict, load_dataset

    if not args.eval_only:
        for name in (JOBS if args.which == "all" else {args.which: JOBS[args.which]}):
            config_name, out_dir, splits = JOBS[name]
            ds = load_dataset(args.repo, config_name)
            out = ROOT / out_dir
            out.mkdir(parents=True, exist_ok=True)
            for split, stem in splits:
                if split not in ds:
                    raise SystemExit(f"ERROR: {args.repo}[{config_name}] has no '{split}' split")
                target = out / f"{stem}.jsonl"
                ds[split].to_json(str(target))
                print(f"wrote {target.relative_to(ROOT)} ({len(ds[split])} rows)")

    # held-out evaluation suite (separate repo by design)
    eval_repo = args.repo if args.repo.endswith("-eval") else f"{args.repo}-eval"
    eval_dir = ROOT / "datasets/evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(eval_repo)
    assert isinstance(ds, DatasetDict)
    for dom in ("algo", "coding", "plan", "rag", "tool"):
        if dom not in ds:
            raise SystemExit(f"ERROR: {eval_repo} has no '{dom}' split")
        target = eval_dir / f"test_{dom}.jsonl"
        ds[dom].to_json(str(target))
        print(f"wrote {target.relative_to(ROOT)} ({len(ds[dom])} rows)")

    print("\nverify: python scripts/check_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
