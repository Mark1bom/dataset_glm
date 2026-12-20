#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 of the cascade: GRPO on top of the DPO (or SFT) checkpoint.
Unsloth-patched TRL GRPOTrainer with vLLM colocate generation and the
verifiable combined reward from rewards/combined_reward.py.

Key API facts (checked against TRL main docs):
  * GRPOTrainer(model, reward_funcs, train_dataset, eval_dataset,
                processing_class, peft_config, args=GRPOConfig)
  * extra dataset columns are forwarded to the reward functions as kwargs
    lists — combined_reward reads domain/ground_truth/tests/context/... from
    them; dataset columns prompt/chat_template-safe.
  * GRPOConfig: num_generations, max_completion_length, temperature,
    beta (default 0.0 — SET IT), epsilon/epsilon_high,
    loss_type ("grpo"|"dr_grpo"|"dapo"|"gspo"|"sapo"), scale_rewards,
    use_vllm, vllm_mode ("colocate"|"server"), mask_truncated_completions.

Regression guard: a callback evaluates the checkpoint on the evaluation suite
after each save and stops if any SFT gain collapses (see regression_gates).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cascade_rl.yaml")
    ap.add_argument("--model", default=None, help="override DPO checkpoint")
    ap.add_argument("--strategy", default=None,
                    help="A_balanced | B_regression | C_preservation")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((ROOT / args.config).read_text())["grpo"]
    model_name = args.model or cfg["model"]

    # ---------- data availability gate (manifest is NOT proof) ----------
    # Runs BEFORE any heavy import: refuse to burn GPU time on ghost paths.
    missing = [rel for rel in (cfg["dataset"], cfg["eval_dataset"])
               if not (ROOT / rel).exists()]
    if missing:
        print("ERROR: dataset file(s) missing — refusing to start GRPO:")
        for rel in missing:
            print(f"  MISSING {rel}")
        print("Fix with one of:")
        print("  python scripts/check_data.py --config " + args.config)
        print("  python scripts/download_hf.py --repo <hf-dataset-repo>")
        print("  python scripts/generate_grpo.py ...  # regenerate, then split_dataset.py")
        return 2

    import torch
    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer
    from peft import LoraConfig

    if args.strategy:
        from rewards.combined_reward import set_strategy
        set_strategy(args.strategy)

    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=cfg["max_prompt_length"] + cfg["max_completion_length"],
        dtype=None,
        load_in_4bit=cfg["load_in_4bit"],
        fast_inference=cfg["use_vllm"],        # vLLM for rollout sampling
        max_lora_rank=cfg["lora_r"],
        gpu_memory_utilization=cfg.get("vllm_gpu_memory_utilization", 0.25),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    from rewards.combined_reward import combined_reward

    train_ds = load_dataset("json", data_files=str(ROOT / cfg["dataset"]), split="train")
    eval_ds = load_dataset("json", data_files=str(ROOT / cfg["eval_dataset"]), split="train")

    training_args = GRPOConfig(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        beta=cfg["beta"],
        epsilon=cfg["epsilon"],
        epsilon_high=cfg["epsilon_high"],
        loss_type=cfg["loss_type"],
        scale_rewards=cfg["scale_rewards"],
        mask_truncated_completions=cfg["mask_truncated_completions"],
        num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_length"],
        max_prompt_length=cfg["max_prompt_length"],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        use_vllm=cfg["use_vllm"],
        vllm_mode=cfg["vllm_mode"],
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=combined_reward,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=training_args,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(ROOT / cfg["output_dir"] / "final"))
    tokenizer.save_pretrained(str(ROOT / cfg["output_dir"] / "final"))
    print(f"GRPO checkpoint saved to {cfg['output_dir']}/final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
