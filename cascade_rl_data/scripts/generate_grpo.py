#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate GRPO task pools (train) and evaluation test sets.

  python scripts/generate_grpo.py --purpose train  --n-per-domain 2000 \
      --out datasets/grpo
  python scripts/generate_grpo.py --purpose eval   --n-per-domain 500  \
      --out datasets/evaluation --prefix test_
  python scripts/generate_grpo.py --purpose smoke  --n-per-domain 50   \
      --out datasets/smoke --prefix grpo_

Properties:
  * seed=42, per-example RNGs are disjoint per (domain, purpose, index);
  * eval uses purpose='eval' with a different seed base -> no prompt overlap
    with train (deduplicate_dataset.py double-checks cross-set hashes);
  * CODING tasks: the reference solution is EXECUTED against visible+hidden
    tests before the task is accepted (reward computability guaranteed).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import (DOMAINS, write_jsonl, read_jsonl,  # noqa: E402
                                       rng_for)
from scripts.generators import gen_algo, gen_coding, gen_plan, gen_rag, gen_tool  # noqa: E402
from rewards.coding_reward import run_tests  # noqa: E402

GENERATORS = {"ALGO": gen_algo, "CODING": gen_coding, "PLAN": gen_plan,
              "RAG": gen_rag, "TOOL": gen_tool}


def _verify_coding_task(t) -> bool:
    """Execute the reference solution against visible+hidden tests."""
    code = t.solution
    ok = run_tests(code, list(t.tests) + list(t.hidden_tests), fn=t.fn_name)
    return ok["error"] is None and ok["passed"] == ok["total"]


def _verify_coding_pool(tasks):
    with ProcessPoolExecutor(max_workers=12) as ex:
        flags = list(ex.map(_verify_coding_task, tasks, chunksize=8))
    return [t for t, f in zip(tasks, flags) if f]


def generate_domain(domain: str, n: int, purpose: str) -> list:
    mod = GENERATORS[domain]
    t0 = time.time()
    # eval/smoke use a larger overshoot because dedup later removes
    # in-file near-duplicates from small-template domains
    overshoot = {"train": 1.05, "eval": 1.8, "smoke": 1.8}[purpose]
    tasks = mod.generate(int(n * overshoot), purpose)
    if domain == "CODING":
        tasks = _verify_coding_pool(tasks)
    tasks = tasks[:n]
    print(f"  {domain}: {len(tasks)} tasks in {time.time() - t0:.1f}s")
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", choices=["train", "eval", "smoke"], required=True)
    ap.add_argument("--n-per-domain", type=int, default=2000)
    ap.add_argument("--out", default="datasets/grpo")
    ap.add_argument("--prefix", default="grpo_")
    ap.add_argument("--domains", default="all")
    args = ap.parse_args()
    domains = DOMAINS if args.domains == "all" else [d.strip().upper() for d in args.domains.split(",")]

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for domain in domains:
        tasks = generate_domain(domain, args.n_per_domain, args.purpose)
        rows = [t.grpo(i) for i, t in enumerate(tasks)]
        path = out / f"{args.prefix}{domain.lower()}.jsonl"
        write_jsonl(path, rows)
        print(f"  wrote {path} ({len(rows)})")
        all_rows.extend(rows)
    if len(domains) > 1:
        path = out / f"{args.prefix}all.jsonl"
        write_jsonl(path, all_rows)
        print(f"  wrote {path} ({len(all_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
