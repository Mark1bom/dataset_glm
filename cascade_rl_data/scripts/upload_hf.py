#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upload datasets to the Hugging Face Hub as DatasetDicts (train/validation).

DPO  -> <repo>/dpo        (DatasetDict: train, validation)
GRPO -> <repo>/grpo       (DatasetDict: train, validation)
EVAL -> <repo>/evaluation (SEPARATE repo/config, NEVER given to a trainer)

Usage (after `pip install datasets huggingface_hub` and `huggingface-cli login`):
  python scripts/upload_hf.py --repo yourname/qwen3-4b-cascade-rl-data --which all
"""
from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def build_datasetdict(train_path: Path, val_path: Path) -> DatasetDict:
    train = Dataset.from_json(str(train_path))
    val = Dataset.from_json(str(val_path))
    return DatasetDict({"train": train, "validation": val})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. yourname/qwen3-4b-cascade-rl-data")
    ap.add_argument("--which", choices=["dpo", "grpo", "evaluation", "all"], default="all")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    jobs = {
        "dpo": (ROOT / "datasets/dpo/dpo_all_train.jsonl",
                ROOT / "datasets/dpo/dpo_all_validation.jsonl"),
        "grpo": (ROOT / "datasets/grpo/grpo_all_train.jsonl",
                 ROOT / "datasets/grpo/grpo_all_validation.jsonl"),
    }

    if args.which in ("dpo", "all"):
        dpo = build_datasetdict(*jobs["dpo"])
        dpo.push_to_hub(f"{args.repo}", config_name="dpo", private=args.private)
        print(f"pushed dpo -> {args.repo} (config dpo)")

    if args.which in ("grpo", "all"):
        grpo = build_datasetdict(*jobs["grpo"])
        grpo.push_to_hub(f"{args.repo}", config_name="grpo", private=args.private)
        print(f"pushed grpo -> {args.repo} (config grpo)")

    if args.which in ("evaluation", "all"):
        # evaluation goes to a SEPARATE dataset so it can never be pulled into
        # a trainer by accident
        eval_ds = DatasetDict({
            dom: Dataset.from_json(str(ROOT / f"datasets/evaluation/test_{dom}.jsonl"))
            for dom in ["algo", "coding", "plan", "rag", "tool"]
        })
        eval_ds.push_to_hub(f"{args.repo}-eval", private=args.private)
        print(f"pushed evaluation -> {args.repo}-eval")

    # smoke-test how a consumer will load it
    print("verify with:")
    print(f"  load_dataset('{args.repo}', 'dpo')")
    print(f"  load_dataset('{args.repo}', 'grpo')")
    print(f"  load_dataset('{args.repo}-eval')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
