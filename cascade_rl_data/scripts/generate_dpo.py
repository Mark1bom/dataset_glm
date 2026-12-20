#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construct DPO preference pairs.

TWO MODES
---------
--mode sft_candidates (PRODUCTION; needs the SFT checkpoint + GPU)
   1. take the GRPO train task pool as prompts,
   2. sample K candidates from LadiesMan69/qwen3-4b-sft-cascadeRL
      (temperature, top_p, seeds recorded in meta),
   3. score every candidate with the VERIFIABLE domain rewards
      (execution / constraint checker / groundedness / env execution),
   4. chosen = best-scoring candidate; rejected = a plausible candidate with a
      strictly lower score (must contain a real, localised failure — never
      empty/garbage), preference gap recorded in meta,
   5. tasks where no candidate separation is found are DROPPED.
   Then: python scripts/split_dataset.py datasets/dpo/dpo_all_sft.jsonl \
             --eval-against datasets/evaluation --out datasets/dpo

--mode synthetic (SMOKE / DEBUG ONLY — DEPRECATED for production; no GPU)
   Seed tasks come from scripts/generators/*. Chosen responses are constructed
   correct, rejected responses contain ONE documented, verified error.
   Synthetic pairs do NOT reflect real SFT failure modes and must never be
   used as production training data. Legitimate uses: offline pipeline
   validation (see build_smoke_dpo.py) and unit-testing the trainer.

Usage:
  python scripts/generate_dpo.py --mode sft_candidates \
      --model LadiesMan69/qwen3-4b-sft-cascadeRL \
      --tasks datasets/grpo/grpo_all.jsonl --k 4 --out datasets/dpo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import DOMAINS, write_jsonl  # noqa: E402
from scripts.generators import gen_algo, gen_coding, gen_plan, gen_rag, gen_tool  # noqa: E402
from rewards.coding_reward import run_tests, extract_code  # noqa: E402
from rewards.algo_reward import algo_score  # noqa: E402

GENERATORS = {"ALGO": gen_algo, "CODING": gen_coding, "PLAN": gen_plan,
              "RAG": gen_rag, "TOOL": gen_tool}
DEFAULT_N = {"ALGO": 2000, "CODING": 1200, "PLAN": 1500, "RAG": 1500, "TOOL": 1500}


# ------------------------------------------------------------------ synthetic
def _verify_coding_pair(t):
    """chosen must pass ALL tests; rejected must FAIL at least one."""
    ch = run_tests(extract_code(t.chosen_response), list(t.tests) + list(t.hidden_tests),
                   fn=t.fn_name)
    rj = run_tests(extract_code(t.rejected_response), list(t.tests) + list(t.hidden_tests),
                   fn=t.fn_name)
    ch_ok = ch["error"] is None and ch["passed"] == ch["total"]
    rj_fail = (rj["error"] is not None) or (rj["passed"] < rj["total"])
    if not (ch_ok and rj_fail):
        return None
    t.evidence = {
        **(t.evidence or {}),
        "chosen_tests_passed": f"{ch['passed']}/{ch['total']}",
        "rejected_tests_passed": f"{rj['passed']}/{rj['total']}",
        "rejected_error": rj["error"],
        "method": "execution",
    }
    return t


def build_synthetic(domain: str, n: int) -> list:
    # per-domain raw overshoot so that AFTER dedup + execution-verification
    # the requested count is met (data quality filters consume part of the pool)
    overshoot = {"ALGO": 1.2, "CODING": 3.0, "PLAN": 1.05, "RAG": 1.05,
                 "TOOL": 1.8}.get(domain, 1.05)
    tasks = GENERATORS[domain].generate(int(n * overshoot), "train")
    if domain == "CODING":
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(_verify_coding_pair, tasks, chunksize=8))
        tasks = [t for t in res if t is not None]
        print(f"  CODING execution-verified pairs: {len(tasks)} "
              f"({time.time() - t0:.0f}s)")
    return tasks[:n]


# ------------------------------------------------------------- sft candidates
def sft_candidates_to_rows(tasks_path: str, model: str, k: int, temperature: float,
                           top_p: float, seed: int, min_gap: float,
                           max_new_tokens: int, max_seq_length: int,
                           max_tasks: int = 100000, domain: str = "all",
                           purpose: str | None = None) -> list:
    """Sample K candidates from the SFT model and build evidence-based pairs.

    Returns the row dicts (does not write anything). Shared by the production
    pipeline (generate_dpo.py) and build_smoke_dpo.py.
    """
    import torch
    from unsloth import FastLanguageModel  # Colab: pip install unsloth
    from scripts.generators.common import read_jsonl

    tasks = read_jsonl(tasks_path)
    if domain != "all":
        tasks = [t for t in tasks if t["domain"] == domain]
    tasks = tasks[:max_tasks]

    model_obj, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
        fast_inference=True,   # vLLM sampling
        max_lora_rank=64,
    )
    FastLanguageModel.for_inference(model_obj)

    from rewards.combined_reward import DOMAIN_REWARDS
    out_rows = []
    stats = {"pairs": 0, "dropped_no_separation": 0, "dropped_all_fail": 0}
    for t in tasks:
        prompt_text = tokenizer.apply_chat_template(
            t["prompt"], tokenize=False, add_generation_prompt=True)
        gens = []
        for kk in range(k):
            torch.manual_seed(seed + kk)  # reproducible per-candidate seeds
            ids = model_obj.generate(
                **tokenizer(prompt_text, return_tensors="pt").to(model_obj.device),
                do_sample=True, temperature=temperature, top_p=top_p,
                top_k=50, max_new_tokens=max_new_tokens)
            text = tokenizer.decode(ids[0][ids[0].shape[-1] - max_new_tokens:],
                                    skip_special_tokens=True)
            gens.append((text, seed + kk))
        # score all candidates with the verifiable domain reward
        fn = DOMAIN_REWARDS[t["domain"]]
        kwargs = {c: t[c] for c in ("ground_truth", "tests", "hidden_tests",
                                    "constraints", "context", "answerable",
                                    "tools", "env", "expected_args") if c in t}
        if t["domain"] == "CODING":
            kwargs["ground_truth"] = t.get("ground_truth") or "solve"
        scores = fn([t["prompt"]] * len(gens), [g[0] for g in gens], **kwargs)
        order = sorted(range(len(gens)), key=lambda i: -scores[i])
        best = order[0]
        # rejected: best candidate that is strictly worse AND not garbage
        rejected = None
        for i in order[1:]:
            if scores[i] >= scores[best] - min_gap:
                continue
            text = gens[i][0]
            if len(text.strip()) < 20:          # garbage guard
                continue
            if t["domain"] == "ALGO" and "\\boxed" not in text:
                continue                        # not format-plausible
            rejected = i
            break
        if rejected is None:
            stats["dropped_no_separation"] += 1
            continue
        if scores[best] <= 0.05:
            stats["dropped_all_fail"] += 1      # no candidate is actually correct
            continue
        meta = {
            "method": "sft_candidates",
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
            "k": k,
            "ground_truth": t.get("ground_truth"),
            "scores": [round(float(s), 4) for s in scores],
            "chosen_idx": best,
            "rejected_idx": rejected,
            "evidence": {
                "reward_function": t["domain"],
                "chosen_score": round(float(scores[best]), 4),
                "rejected_score": round(float(scores[rejected]), 4),
            },
        }
        if purpose:
            meta["purpose"] = purpose
        out_rows.append({
            "id": f"dpo-sft-{t['domain'].lower()}-{t['id']}",
            "prompt": t["prompt"],
            "chosen": [{"role": "assistant", "content": gens[best][0]}],
            "rejected": [{"role": "assistant", "content": gens[rejected][0]}],
            "domain": t["domain"],
            "task_type": t.get("task_type"),
            "difficulty": t.get("difficulty"),
            "seed": seed,
            "meta": meta,
        })
        stats["pairs"] += 1
        if stats["pairs"] % 100 == 0:
            print(f"  {stats['pairs']} pairs built ({stats['dropped_no_separation']} dropped)")
    print(json.dumps(stats))
    return out_rows


def sft_candidates(args) -> int:
    """Sample K candidates from the SFT model and build evidence-based pairs."""
    rows = sft_candidates_to_rows(
        tasks_path=args.tasks, model=args.model, k=args.k,
        temperature=args.temperature, top_p=args.top_p, seed=args.seed,
        min_gap=args.min_gap, max_new_tokens=args.max_new_tokens,
        max_seq_length=args.max_seq_length, max_tasks=args.max_tasks,
        domain=args.domain)
    from scripts.generators.common import write_jsonl

    out = ROOT / args.out / f"dpo_{args.domain.lower()}_sft.jsonl"
    write_jsonl(out, rows)
    print(f"wrote {out}")
    return 0


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sft_candidates", "synthetic"],
                    default="sft_candidates",
                    help="sft_candidates = PRODUCTION (real SFT samples); "
                         "synthetic = smoke/debug only, never production")
    ap.add_argument("--out", default="datasets/dpo")
    ap.add_argument("--domain", default="all",
                    help="single domain for sft_candidates mode")
    ap.add_argument("--n-algo", type=int, default=DEFAULT_N["ALGO"])
    ap.add_argument("--n-coding", type=int, default=DEFAULT_N["CODING"])
    ap.add_argument("--n-plan", type=int, default=DEFAULT_N["PLAN"])
    ap.add_argument("--n-rag", type=int, default=DEFAULT_N["RAG"])
    ap.add_argument("--n-tool", type=int, default=DEFAULT_N["TOOL"])
    # sft_candidates options
    ap.add_argument("--model", default="LadiesMan69/qwen3-4b-sft-cascadeRL")
    ap.add_argument("--tasks", default="datasets/grpo/grpo_all.jsonl")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max-tasks", type=int, default=100000)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-gap", type=float, default=0.15,
                    help="minimum verifiable reward gap chosen-vs-rejected")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "sft_candidates":
        return sft_candidates(args)

    counts = {"ALGO": args.n_algo, "CODING": args.n_coding, "PLAN": args.n_plan,
              "RAG": args.n_rag, "TOOL": args.n_tool}
    all_rows = []
    for domain in DOMAINS:
        t0 = time.time()
        tasks = build_synthetic(domain, counts[domain])
        rows = [t.dpo(i) for i, t in enumerate(tasks)]
        path = out / f"dpo_{domain.lower()}.jsonl"
        write_jsonl(path, rows)
        print(f"  {domain}: wrote {path} ({len(rows)}) in {time.time() - t0:.1f}s")
        all_rows.extend(rows)
    path = out / "dpo_all.jsonl"
    write_jsonl(path, all_rows)
    print(f"  wrote {path} ({len(all_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
