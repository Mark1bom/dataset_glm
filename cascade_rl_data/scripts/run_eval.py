#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation suite runner (ablation study).

Loads a checkpoint, answers every task in datasets/evaluation/test_<domain>.jsonl
and scores the answers with the SAME verifiable rewards used for GRPO
(no LLM judge), producing per-domain metrics and the ablation table row:

  ALGO   -> pass@1 (boxed exact match)
  CODING -> execution success + mean sandbox score
  PLAN   -> constraint satisfaction (all-constraints-passed rate)
  RAG    -> correctness (grounded containment), faithfulness (groundedness),
            abstention accuracy on unanswerable
  TOOL   -> tool-call accuracy + mean env score

Usage on a GPU machine:
  python scripts/run_eval.py --model LadiesMan69/qwen3-4b-sft-cascadeRL \
      --out reports/sft.json
  python scripts/run_eval.py --model outputs/dpo/final --out reports/sft_dpo.json
  ...
  python scripts/ablation_table.py reports/*.json   # prints the comparison
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import read_jsonl  # noqa: E402
from rewards.algo_reward import algo_score  # noqa: E402
from rewards.coding_reward import coding_score  # noqa: E402
from rewards.plan_reward import check_plan  # noqa: E402
from rewards.rag_reward import rag_score  # noqa: E402
from rewards.tool_reward import tool_score  # noqa: E402
from rewards.combined_reward import COMBINED_STRATEGIES  # noqa: E402


def evaluate_model(model_name: str, data_dir: Path, max_new_tokens: int = 768,
                   limit: int | None = None, seed: int = 42) -> dict:
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name, max_seq_length=2048, dtype=None,
        load_in_4bit=True, fast_inference=False)
    FastLanguageModel.for_inference(model)
    torch = __import__("torch")

    results = {}
    for dom in ["algo", "coding", "plan", "rag", "tool"]:
        rows = read_jsonl(data_dir / f"test_{dom}.jsonl")
        if limit:
            rows = rows[:limit]
        scores, detail = [], {"pass": 0}
        for i, ex in enumerate(rows):
            torch.manual_seed(seed + i)
            prompt = tokenizer.apply_chat_template(
                ex["prompt"], tokenize=False, add_generation_prompt=True)
            ids = tokenizer(prompt, return_tensors="pt").to(model.device)
            out = model.generate(**ids, do_sample=False,
                                 max_new_tokens=max_new_tokens)
            text = tokenizer.decode(out[0][out[0].shape[-1]:], skip_special_tokens=True)
            d = ex["domain"]
            if d == "ALGO":
                s = algo_score(text, ex["ground_truth"])
                detail["pass"] += 1 if s == 1.0 else 0
            elif d == "CODING":
                s = coding_score(text, ex["tests"], ex["hidden_tests"],
                                 fn=ex.get("ground_truth", "solve"))
                detail["pass"] += 1 if s == 1.0 else 0
            elif d == "PLAN":
                chk = check_plan(text, ex.get("constraints") or {})
                s = chk["score"]
                detail["pass"] += 1 if not chk["violations"] else 0
            elif d == "RAG":
                s = rag_score(text, ex["context"], ex["ground_truth"],
                              ex.get("answerable", True))
                detail["pass"] += 1 if s >= 0.9 else 0
            else:  # TOOL
                s = tool_score(text, ex["tools"], ex["env"],
                               ex["ground_truth"] if ex["ground_truth"] != "none" else None,
                               ex.get("expected_args", {}))
                detail["pass"] += 1 if s >= 0.99 else 0
            scores.append(s)
            if (i + 1) % 100 == 0:
                print(f"  {dom}: {i + 1}/{len(rows)}")
        n = len(scores)
        results[dom.upper()] = {
            "mean_score": round(sum(scores) / n, 4),
            "success_rate": round(detail["pass"] / n, 4),
            "n": n,
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="datasets/evaluation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    res = evaluate_model(args.model, ROOT / args.data, args.max_new_tokens,
                         args.limit)
    # weighted overall score under each weighting strategy
    weighted = {}
    for strat, w in COMBINED_STRATEGIES.items():
        weighted[strat] = round(sum(w[d] * res[d]["mean_score"] for d in w), 4)
    report = {"model": args.model, "results": res, "weighted": weighted,
              "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
