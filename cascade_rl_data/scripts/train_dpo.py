#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2 of the cascade: DPO on top of the SFT checkpoint.
Unsloth-patched TRL DPOTrainer, QLoRA, verified against current TRL docs:

  * DPOConfig(beta=0.1, max_length=..., loss_type="sigmoid", ...)
  * dataset format: {"prompt": [messages], "chosen": [messages],
                     "rejected": [messages]}  (conversational, explicit prompt)
  * with a peft_config / PeftModel, TRL uses the policy model itself as the
    reference (implicit ref = frozen initial LoRA weights), so passing
    ref_model=None is correct for LoRA-DPO.

Run on Colab (T4/L4 ok, A100 better):
  python scripts/train_dpo.py --config configs/cascade_rl.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import torch
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer
    from transformers import AutoTokenizer
    from peft import LoraConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cascade_rl.yaml")
    ap.add_argument("--model", default=None, help="override SFT checkpoint")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((ROOT / args.config).read_text())["dpo"]
    model_name = args.model or cfg["model"]

    # ---------- Unsloth loading (4-bit, fast attention) ----------
    from unsloth import FastLanguageModel, PatchDPOTrainer
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=cfg["max_length"],
        dtype=None,                 # auto (bf16 where supported)
        load_in_4bit=cfg["load_in_4bit"],
    )
    PatchDPOTrainer()               # no-op on recent TRL, required on older ones

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    train_ds = load_dataset("json", data_files=str(ROOT / cfg["dataset"]),
                            split="train")
    eval_ds = load_dataset("json", data_files=str(ROOT / cfg["eval_dataset"]),
                           split="train")
    keep = ["prompt", "chosen", "rejected"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names
                                        if c not in keep])
    eval_ds = eval_ds.remove_columns([c for c in eval_ds.column_names
                                      if c not in keep])

    training_args = DPOConfig(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"],
        beta=cfg["beta"],
        loss_type=cfg["loss_type"],
        max_prompt_length=cfg["max_prompt_length"],
        max_length=cfg["max_length"],
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        optim=cfg["optim"],
        logging_steps=cfg["logging_steps"],
        eval_strategy=cfg["eval_strategy"],
        eval_steps=cfg["eval_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,             # implicit reference (LoRA) — see docstring
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(ROOT / cfg["output_dir"] / "final"))
    tokenizer.save_pretrained(str(ROOT / cfg["output_dir"] / "final"))
    print(f"DPO checkpoint saved to {cfg['output_dir']}/final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
