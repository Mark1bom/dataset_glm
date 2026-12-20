#!/bin/bash
# Held-out DPO evaluation across ALL five domains (ALGO, CODING, PLAN, RAG, TOOL).
#
# Runs the verifiable-reward evaluation suite (datasets/evaluation/test_*.jsonl,
# NEVER seen in training) for:
#   1. the SFT reference checkpoint,
#   2. the smoke DPO checkpoint (if present)  — sanity only, NOT a benchmark,
#   3. the production DPO checkpoint,
# then prints the ablation comparison with regression-gate checks.
#
# Metrics per domain (no LLM judge):
#   ALGO   pass@1 (boxed exact match)
#   CODING execution success
#   PLAN   constraint satisfaction
#   RAG    faithfulness / groundedness / abstention
#   TOOL   tool-call accuracy
#
# Usage (GPU machine):
#   bash scripts/eval_heldout.sh [DPO_CKPT]
#   bash scripts/eval_heldout.sh outputs/dpo/final
set -euo pipefail
cd "$(dirname "$0")/.."

DPO_CKPT="${1:-outputs/dpo/final}"
SFT="LadiesMan69/qwen3-4b-sft-cascadeRL"
EVAL_DATA="datasets/evaluation"

# the held-out suite must actually be on disk before we burn GPU time
if [ ! -f "${EVAL_DATA}/test_algo.jsonl" ]; then
  echo "ERROR: ${EVAL_DATA}/test_*.jsonl missing."
  echo "Download it: python scripts/download_hf.py --repo <repo> --eval-only"
  exit 2
fi

mkdir -p reports

echo "== [1/3] SFT reference on held-out =="
python scripts/run_eval.py --model "${SFT}" --data "${EVAL_DATA}" --out reports/eval_sft.json

if [ -d "outputs/dpo_smoke/final" ]; then
  echo "== [2/3] smoke DPO on held-out (pipeline sanity, NOT a benchmark) =="
  python scripts/run_eval.py --model outputs/dpo_smoke/final --data "${EVAL_DATA}" \
      --out reports/eval_dpo_smoke.json
fi

echo "== [3/3] production DPO (${DPO_CKPT}) on held-out =="
python scripts/run_eval.py --model "${DPO_CKPT}" --data "${EVAL_DATA}" --out reports/eval_dpo.json

echo "== ablation table =="
python scripts/ablation_table.py reports/eval_sft.json reports/eval_dpo*.json
