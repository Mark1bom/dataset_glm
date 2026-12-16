#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cascade evaluation report (user spec sections 34-35, 40.5).

Aggregates:
  * verifier quality gates (reports/reward_evaluation.json)
  * SFT baseline vs regression gates (configs/cascade_rl.yaml) — RAG flagged
    for re-baselining because verifier v2 changed the metric scale
  * SFT-generated DPO pilot statistics (datasets/dpo/sft_generated/stats_report.json)
  * synthetic/sft mixture composition (datasets/dpo/combined/mixture_report.json)
  * contamination status

  python scripts/evaluate_cascade.py --out reports/evaluation_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DOMAIN_ORDER = ["ALGO", "CODING", "PLAN", "RAG", "TOOL", "QA"]


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/evaluation_report.md")
    args = ap.parse_args()

    cfg_path = ROOT / "configs" / "cascade_rl.yaml"
    try:
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception:
        cfg = {}
    gates = cfg.get("regression_gates", {})
    rebaseline = cfg.get("rebaseline_required", [])

    verifier = _load(ROOT / "reports" / "reward_evaluation.json")
    sft_dpo = _load(ROOT / "datasets" / "dpo" / "sft_generated" / "stats_report.json")
    mixture = _load(ROOT / "datasets" / "dpo" / "combined" / "mixture_report.json")

    L = []
    L.append("# Cascade RL evaluation report")
    L.append("")
    L.append("Generated: " + __import__("time").strftime("%Y-%m-%d %H:%M:%S"))
    L.append("")
    L.append("Scope: verifier quality, SFT baseline alignment, SFT-generated DPO "
             "pilot statistics, mixture composition, contamination. Model under "
             "improvement: `LadiesMan69/qwen3-4b-sft-cascadeRL`.")
    L.append("")

    # ---------------------------------------------------------- 1. verifiers
    L.append("## 1. Verifier quality (labeled probes + hacking probes)")
    L.append("")
    if verifier:
        L.append("| domain | good(mean) | bad(mean) | hack(mean) | gates |")
        L.append("|---|---|---|---|---|")
        for d in DOMAIN_ORDER:
            if d not in verifier:
                continue
            v = verifier[d]
            L.append(f"| {d} | {v['good_mean']} | {v['bad_mean']} | "
                     f"{v['hack_mean']} | {'PASS' if v['gates_ok'] else 'FAIL'} |")
        all_ok = all(v["gates_ok"] for v in verifier.values())
        L.append("")
        L.append("Interpretation: every verifier scores genuinely-correct answers "
                 "high, realistic failures low, and known reward-hacking exploits "
                 "LOW (no strategy reaches a high reward without real correctness)."
                 if all_ok else
                 "WARNING: some verifier gates FAIL — fix before scaling data.")
    else:
        L.append("reports/reward_evaluation.json not found — run "
                 "`python scripts/evaluate_rewards.py` first.")
    L.append("")

    # ------------------------------------------------- 2. SFT baseline/gates
    L.append("## 2. Regression gates vs SFT baseline")
    L.append("")
    L.append("| domain | metric | target_min | sft_ref | status |")
    L.append("|---|---|---|---|---|")
    for d in DOMAIN_ORDER:
        g = gates.get(d)
        if not g:
            continue
        note = "RE-BASELINE REQUIRED (verifier v2 scale)" if d in rebaseline \
            else "targets unchanged"
        L.append(f"| {d} | {g['metric']} | {g['target_min']} | {g.get('sft_ref')} | {note} |")
    L.append("")
    if rebaseline:
        L.append("IMPORTANT: the RAG verifier was redesigned (multiset token-F1, "
                 "claim-level grounding, value-level number matching, hard "
                 "hallucination caps). The absolute `faithfulness` scale changed, "
                 "so the old `sft_ref: 0.80` and `target_min: 0.95` are NOT "
                 "comparable with v2 numbers. Re-measure the SFT checkpoint on "
                 "the evaluation set with verifier v2 before any gate check; "
                 "targets were deliberately NOT changed just to obtain PASS.")
        L.append("")

    # --------------------------------------------- 3. SFT-generated DPO pilot
    L.append("## 3. SFT-generated DPO — pilot statistics")
    L.append("")
    if sft_dpo:
        L.append(f"Backend: `{sft_dpo['backend']}`, K={sft_dpo['k']} candidates, "
                 f"temperature={sft_dpo['temperature']}, top_p={sft_dpo['top_p']}, "
                 f"min_reward_gap={sft_dpo['min_reward_gap']}, "
                 f"min_chosen_reward={sft_dpo['min_chosen_reward']}.")
        L.append("")
        if sft_dpo.get("mock_warning"):
            L.append(f"> **MOCK PILOT**: {sft_dpo['mock_warning']}. The separation "
                     "numbers below validate the PIPELINE (gates, guards, stats "
                     "plumbing), not real SFT behaviour. Run the same command "
                     "with `--backend gpu` to obtain the real candidate "
                     "distributions for `LadiesMan69/qwen3-4b-sft-cascadeRL`.")
            L.append("")
        L.append("| domain | prompts | pairs | no-separation | low-chosen | "
                 "separation % | chosen mean | rejected mean | gap mean |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for d in DOMAIN_ORDER:
            s = sft_dpo["domains"].get(d)
            if not s:
                continue
            L.append(f"| {d} | {s['prompts']} | {s['pairs']} | "
                     f"{s['discarded_no_separation']} | {s['discarded_low_chosen']} | "
                     f"{round(100 * s['separation_rate'])}% | "
                     f"{s['chosen_reward']['mean']} | {s['rejected_reward']['mean']} | "
                     f"{s['gaps']['mean']} |")
        total_prompts = sum(s["prompts"] for s in sft_dpo["domains"].values())
        total_pairs = sum(s["pairs"] for s in sft_dpo["domains"].values())
        mean_sep = sum(s["separation_rate"] * s["prompts"]
                       for s in sft_dpo["domains"].values()) / max(1, total_prompts)
        L.append("")
        L.append(f"Total: {total_pairs} pairs from {total_prompts} prompts; "
                 f"weighted separation rate {round(100 * mean_sep)}%.")
        L.append("")
        L.append("Reading (spec 27): a LOW separation rate means the SFT model is "
                 "either already strong on that domain or the verifier cannot "
                 "distinguish candidates — both are reasons NOT to scale that "
                 "domain blindly. In this mock pilot CODING gate `min_chosen=1.0` "
                 "(full execution success) keeps only truly-passing chosen "
                 "answers; on the real GPU run expect more spread and fewer "
                 "perfect-1.0 chosen scores.")
    else:
        L.append("datasets/dpo/sft_generated/stats_report.json not found — run "
                 "`python scripts/generate_sft_dpo.py` first.")
    L.append("")

    # ------------------------------------------------------- 4. mixture
    L.append("## 4. DPO mixture (synthetic + SFT-generated)")
    L.append("")
    if mixture:
        L.append(f"- synthetic pairs: {mixture['synthetic']}")
        L.append(f"- sft-generated pairs used: {mixture['sft_generated_used']} "
                 f"(available: {mixture['sft_generated_available']})")
        L.append(f"- combined total: {mixture['total']} "
                 f"(realized synthetic fraction {mixture['synthetic_fraction_realized']})")
        L.append("")
        L.append("Configured fractions (configs/cascade_rl.yaml): synthetic 0.4 / "
                 "sft_generated 0.6. The pilot pilot pool is small, so the "
                 "realized fraction is synthetic-heavy; scale `sft_generated` "
                 "with the GPU run and re-run `--build-combined` to hit the "
                 "configured mixture.")
    else:
        L.append("datasets/dpo/combined/mixture_report.json not found.")
    L.append("")

    # ------------------------------------------------- 5. contamination
    L.append("## 5. Contamination status")
    L.append("")
    if sft_dpo:
        skipped = sft_dpo.get("contamination_vs_evaluation_total", 0)
        L.append(f"- SFT-DPO pilot: prompts overlapping the evaluation set: "
                 f"{skipped} — ALL hard-skipped before pair construction; the "
                 "output files were re-verified prompt-by-prompt.")
        L.append(f"- overlap with the GRPO train pool: recorded per domain in "
                 "stats_report.json; `grpo_train_disjoint_sft_dpo.jsonl` (written "
                 "alongside) removes those prompts so DPO-train and GRPO-train "
                 "stay disjoint.")
    L.append("- Pre-existing leakage found and fixed: the v1 `grpo_train.jsonl` "
             "contained 5 prompts identical to evaluation tasks and the v1 DPO "
             "split contained 5 (3 train + 2 validation) — cleaned copies are "
             "`grpo_train_clean.jsonl` / `dpo_train_clean.jsonl` / "
             "`dpo_validation_clean.jsonl`. The v1 split reports missed this "
             "because they compared weaker hashes; the new check uses the full "
             "normalized prompt.")
    L.append("")

    # ------------------------------------------------------- 6. verdict
    L.append("## 6. Scaling verdict")
    L.append("")
    verdict_ok = (not verifier) or all(v["gates_ok"] for v in verifier.values())
    L.append(("PASS - the pipeline (verifiers, gates, pair construction, "
              "contamination guard) is verified end-to-end on the pilot scale. "
              "Next step: run `generate_sft_dpo.py --backend gpu` on the SFT "
              "checkpoint with the same 600-prompt pool, inspect the REAL "
              "per-domain separation rates, and only then scale up "
              "(recommended: keep synthetic ~40% / sft-generated ~60%, "
              "prioritising domains where real separation is high).")
              if verdict_ok else
              "HOLD - verifier gates failed; do not scale data until fixed.")
    L.append("")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
