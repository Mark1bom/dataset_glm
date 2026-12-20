#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data availability gate — the manifest is NOT proof a file exists.

Checks every dataset path referenced by a config (dpo.dataset,
dpo.eval_dataset, grpo.dataset, grpo.eval_dataset) against the local
filesystem, reports row counts and sha256 for files that DO exist, and
exits non-zero if anything required for the requested stage is missing.

Exit codes:
  0  all files for the requested stage(s) are present
  1  missing files (never start a training run in this state)
  2  config error

Usage:
  python scripts/check_data.py                       # both stages
  python scripts/check_data.py --stage dpo           # DPO only
  python scripts/check_data.py --config configs/cascade_rl_smoke.yaml
  python scripts/check_data.py --from-hf             # try HF download first
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STAGES = ("dpo", "grpo")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int:
    return sum(1 for line in open(path, encoding="utf-8") if line.strip())


def try_hf_download(repo: str) -> bool:
    """Best-effort download from the HF Dataset repo into local jsonl paths."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  `datasets` not installed — cannot download from HF "
              "(pip install datasets)")
        return False
    ok = True
    for config_name, out_dir, files in (
        ("dpo", "datasets/dpo", ("dpo_train", "dpo_validation")),
        ("grpo", "datasets/grpo", ("grpo_train", "grpo_validation")),
    ):
        try:
            ds = load_dataset(repo, config_name)
        except Exception as e:  # noqa: BLE001
            print(f"  HF load failed for config '{config_name}': {type(e).__name__}: {e}")
            ok = False
            continue
        out = ROOT / out_dir
        out.mkdir(parents=True, exist_ok=True)
        for split, stem in (("train", files[0]), ("validation", files[1])):
            if split not in ds:
                print(f"  HF repo {repo} config '{config_name}' has no '{split}' split")
                ok = False
                continue
            target = out / f"{stem}.jsonl"
            ds[split].to_json(str(target))
            print(f"  downloaded {repo}[{config_name}][{split}] -> {target.relative_to(ROOT)}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cascade_rl.yaml")
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--from-hf", action="store_true",
                    help="attempt download from the HF dataset repo first")
    args = ap.parse_args()

    import yaml
    cfg_path = ROOT / args.config
    if not cfg_path.exists():
        print(f"CONFIG ERROR: {args.config} not found")
        return 2
    cfg = yaml.safe_load(cfg_path.read_text())

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    missing: list[str] = []

    if args.from_hf:
        repo = (cfg.get("storage") or {}).get("hf_dataset_repo")
        if not repo:
            print("CONFIG ERROR: storage.hf_dataset_repo is not set — cannot download")
            return 2
        print(f"Attempting HF download from {repo} ...")
        try_hf_download(repo)

    print(f"\nData gate for config: {args.config}")
    for stage in stages:
        scfg = cfg.get(stage)
        if not scfg:
            print(f"CONFIG ERROR: no '{stage}' section in {args.config}")
            return 2
        for key in ("dataset", "eval_dataset"):
            rel = scfg.get(key)
            if not rel:
                print(f"CONFIG ERROR: {stage}.{key} is not set")
                return 2
            path = ROOT / rel
            if path.exists():
                print(f"  [OK]      {stage}.{key} = {rel} "
                      f"({count_rows(path)} rows, sha256 {sha256(path)[:16]}...)")
            else:
                print(f"  [MISSING] {stage}.{key} = {rel}")
                missing.append(rel)

    if missing:
        print(f"\nRESULT: {len(missing)} file(s) missing — training would fail.")
        print("Fix in ONE of these ways (do NOT trust dataset_manifest.json —")
        print("it describes what SHOULD exist, not what DOES):")
        print("  1. generate locally (production, needs GPU):")
        print("       python scripts/generate_dpo.py --mode sft_candidates \\")
        print("           --model LadiesMan69/qwen3-4b-sft-cascadeRL \\")
        print("           --tasks datasets/grpo/grpo_all.jsonl --k 4 --out datasets/dpo")
        print("       python scripts/split_dataset.py datasets/dpo/dpo_all_sft.jsonl --out datasets/dpo")
        print("  2. download from the HF Dataset repo:")
        print(f"       python scripts/download_hf.py --repo "
              f"{(cfg.get('storage') or {}).get('hf_dataset_repo', '<repo>')}")
        print("  3. for a pipeline smoke run use the committed smoke dataset:")
        print("       python scripts/train_dpo.py --config configs/cascade_rl_smoke.yaml")
        return 1
    print("\nRESULT: all required files present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
