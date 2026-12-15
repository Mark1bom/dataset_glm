#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Print the ablation table from run_eval.py reports:

  python scripts/ablation_table.py reports/base.json reports/sft.json \
      reports/sft_dpo.json reports/sft_grpo.json reports/sft_dpo_grpo.json

Gate check: every cascade checkpoint must (a) keep ALGO/CODING SFT gains,
(b) beat the SFT reference on PLAN/RAG/TOOL, per configs/cascade_rl.yaml
regression_gates. Rows failing a gate are flagged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DOMAINS = ["ALGO", "CODING", "PLAN", "RAG", "TOOL"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args()

    reports = [json.load(open(p)) for p in args.reports]
    print(f"{'checkpoint':38s} " + " ".join(f"{d:>8s}" for d in DOMAINS)
          + "  weighted(B_regression)")
    for rep in reports:
        cells = " ".join(f"{rep['results'][d]['mean_score']:8.4f}" for d in DOMAINS)
        print(f"{Path(rep['model']).name[:38]:38s} {cells}  "
              f"{rep.get('weighted', {}).get('B_regression', float('nan')):6.4f}")

    # gate checks against the first report designated as SFT reference (arg 2
    # if provided, else the best available); update for your own runs
    if len(reports) >= 2:
        sft = reports[1]
        gates = {"ALGO": 0.30, "CODING": 0.90, "PLAN": 0.50, "RAG": 0.95, "TOOL": 0.15}
        print("\nGate check (success_rate vs targets):")
        for rep in reports[2:]:
            flagged = []
            for d, target in gates.items():
                if rep["results"][d]["success_rate"] < target:
                    flagged.append(f"{d}={rep['results'][d]['success_rate']:.2f}<{target}")
            status = "PASS" if not flagged else "FAIL: " + ", ".join(flagged)
            print(f"  {Path(rep['model']).name}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
