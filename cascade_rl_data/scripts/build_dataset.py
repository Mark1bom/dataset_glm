#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end orchestrator (production-like pipeline):

  1. generate GRPO train pool        (scripts/generate_grpo.py)
  2. generate DPO pairs              (scripts/generate_dpo.py)
  3. generate evaluation suite       (scripts/generate_grpo.py --purpose eval)
  4. generate smoke datasets         (scripts/generate_grpo.py --purpose smoke)
  5. validate everything             (scripts/validate_dataset.py)
  6. deduplicate                     (scripts/deduplicate_dataset.py)
  7. split train/validation          (scripts/split_dataset.py)
  8. contamination check vs evaluation
  9. write dataset_manifest.json

Usage:
  python scripts/build_dataset.py                 # full recommended sizes
  python scripts/build_dataset.py --profile smoke # quick end-to-end check
  python scripts/build_dataset.py --profile recommended --skip-generation
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import sha256_file, write_jsonl  # noqa: E402

PROFILES = {
    # DATA QUALITY > DATA QUANTITY: CODING is capped by the number of
    # execution-verified templates; see README for the scaling path.
    "recommended": {"grpo": 2000, "dpo_algo": 2000, "dpo_coding": 1200,
                    "dpo_plan": 1500, "dpo_rag": 1500, "dpo_tool": 1500,
                    "eval": 500, "smoke": 50},
    "large":       {"grpo": 3000, "dpo_algo": 3000, "dpo_coding": 2000,
                    "dpo_plan": 3000, "dpo_rag": 3000, "dpo_tool": 3000,
                    "eval": 750, "smoke": 50},
    "minimum":     {"grpo": 800, "dpo_algo": 700, "dpo_coding": 500,
                    "dpo_plan": 700, "dpo_rag": 700, "dpo_tool": 700,
                    "eval": 300, "smoke": 50},
    "smoke":       {"grpo": 50, "dpo_algo": 50, "dpo_coding": 50,
                    "dpo_plan": 50, "dpo_rag": 50, "dpo_tool": 50,
                    "eval": 20, "smoke": 50},
}


def run(cmd: list[str]) -> int:
    print("+", " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    return r.returncode


def file_sha(path: Path) -> str | None:
    return sha256_file(path) if path.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), default="recommended")
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = PROFILES[args.profile]

    py = sys.executable
    failures = []

    if not args.skip_generation:
        # 1. GRPO train pool
        if run([py, "scripts/generate_grpo.py", "--purpose", "train",
                "--n-per-domain", cfg["grpo"], "--out", "datasets/grpo"]) != 0:
            failures.append("grpo-train")
        # 2. DPO pairs
        if run([py, "scripts/generate_dpo.py", "--mode", "synthetic",
                "--out", "datasets/dpo",
                "--n-algo", cfg["dpo_algo"], "--n-coding", cfg["dpo_coding"],
                "--n-plan", cfg["dpo_plan"], "--n-rag", cfg["dpo_rag"],
                "--n-tool", cfg["dpo_tool"]]) != 0:
            failures.append("dpo-synthetic")
        # 3. evaluation suite
        if run([py, "scripts/generate_grpo.py", "--purpose", "eval",
                "--n-per-domain", cfg["eval"], "--out", "datasets/evaluation",
                "--prefix", "test_"]) != 0:
            failures.append("evaluation")
        # 4. smoke datasets
        if run([py, "scripts/generate_grpo.py", "--purpose", "smoke",
                "--n-per-domain", cfg["smoke"], "--out", "datasets/smoke"]) != 0:
            failures.append("smoke-grpo")
        if run([py, "scripts/generate_dpo.py", "--mode", "synthetic",
                "--out", "datasets/smoke",
                "--n-algo", cfg["smoke"], "--n-coding", cfg["smoke"],
                "--n-plan", cfg["smoke"], "--n-rag", cfg["smoke"],
                "--n-tool", cfg["smoke"]]) != 0:
            failures.append("smoke-dpo")

    # 6. dedup + 8. contamination filter FIRST (training files get rewritten).
    # Per-domain files are deduped, then the *_all files are rebuilt as the
    # concatenation of the cleaned domain files.
    from scripts.generators.common import read_jsonl, write_jsonl as _wj
    from scripts.deduplicate_dataset import dedup as _dedup_rows
    groups = [("datasets/dpo", "dpo_"), ("datasets/grpo", "grpo_"),
              ("datasets/smoke", "dpo_"), ("datasets/smoke", "grpo_"),
              ("datasets/evaluation", "test_")]
    for sub, pre in groups:
        domain_files = [f for f in sorted(Path(ROOT, sub).glob(f"{pre}*.jsonl"))
                        if not (f.name.endswith("_all.jsonl")
                                or f.name.endswith("_train.jsonl")
                                or f.name.endswith("_validation.jsonl"))]
        all_rows = []
        for f in domain_files:
            rows = read_jsonl(f)
            if not rows:
                continue
            deduped, _ = _dedup_rows(rows, threshold=0.85, use_embeddings=False)
            _wj(f, deduped)
            all_rows.extend(deduped)
        _wj(Path(ROOT, sub) / f"{pre}all.jsonl", all_rows)
        print(f"rebuilt {sub}/{pre}all.jsonl ({len(all_rows)})")

    for f in ["datasets/grpo/grpo_all.jsonl", "datasets/dpo/dpo_all.jsonl",
              "datasets/smoke/grpo_all.jsonl", "datasets/smoke/dpo_all.jsonl"]:
        # evaluation is immutable; training rows colliding with it are REMOVED
        run([py, "scripts/filter_contamination.py", f,
             "--against", "datasets/evaluation/test_all.jsonl", "--write"])
    # verify: no exact collisions remain
    for f in ["datasets/grpo/grpo_all.jsonl", "datasets/dpo/dpo_all.jsonl"]:
        if run([py, "scripts/deduplicate_dataset.py", f,
                "--against", "datasets/evaluation/test_all.jsonl"]) != 0:
            failures.append(f"contamination:{f}")

    # 5. validation runs on the cleaned files
    if run([py, "scripts/validate_dataset.py", "datasets/dpo", "datasets/grpo",
            "datasets/evaluation", "datasets/smoke"]) != 0:
        failures.append("validation")

    # 7. splits (train/validation) for both trainers
    run([py, "scripts/split_dataset.py", "datasets/grpo/grpo_all.jsonl",
         "--val-fraction", "0.05", "--out", "datasets/grpo",
         "--eval-against", "datasets/evaluation"])
    run([py, "scripts/split_dataset.py", "datasets/dpo/dpo_all.jsonl",
         "--val-fraction", "0.05", "--out", "datasets/dpo",
         "--eval-against", "datasets/evaluation"])

    # 9. manifest
    if not failures:
        manifest = {
            "version": "v1.0",
            "seed": args.seed,
            "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
            "profile": args.profile,
            "source_models": ["LadiesMan69/qwen3-4b-sft-cascadeRL",
                              "unsloth/Qwen3-4B-Instruct-2507"],
            "domains": ["ALGO", "CODING", "PLAN", "RAG", "TOOL"],
            "counts": {},
            "filters": {
                "dedup": {"normalized_hash": "sha1-16", "near_dup_jaccard": 0.85},
                "dpo": {"require_evidence": True,
                        "rejected_garbage_guard": True,
                        "length_ratio_guard": 3.0,
                        "coding_execution_verified": True},
                "grpo": {"coding_reference_executed": True},
                "contamination": "train/val hashes must not intersect evaluation",
            },
            "files": {},
        }
        for f in sorted((ROOT / "datasets").rglob("*.jsonl")):
            rows = sum(1 for _ in open(f, encoding="utf-8"))
            manifest["counts"][str(f.relative_to(ROOT))] = rows
            manifest["files"][str(f.relative_to(ROOT))] = sha256_file(f)
        with open(ROOT / "dataset_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print("wrote dataset_manifest.json")

    if failures:
        print("FAILURES:", failures)
        return 1
    print("build_dataset: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
