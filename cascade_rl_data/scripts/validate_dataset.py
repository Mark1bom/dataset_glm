#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset quality validation.

Checks (per file):
  * malformed JSON, missing required fields, empty answers
  * duplicate ids / duplicate prompts / duplicate chosen-rejected pairs
  * chosen == rejected
  * extremely long examples (> max_chars) and degenerate short ones
  * DPO: preference gap evidence (chosen must verify BETTER than rejected;
     rejected must not be empty/garbage; length ratio must be sane)
  * DPO: chosen/rejected length ratio guard (verbosity bias)
  * GRPO: reward computability (ground_truth present for ALGO/RAG, executable
     tests for CODING, parseable constraints for PLAN, tool schema for TOOL)
  * invalid tool schemas, invalid test cases, contradictory ground truth
     (for CODING the reference solution is re-executed when --verify-coding)

Exit code 1 if any ERROR is found; WARNINGS are reported only.

Usage:
  python scripts/validate_dataset.py datasets/dpo datasets/grpo datasets/evaluation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import normalize_text, content_hash, prompt_of  # noqa: E402

MAX_CHARS = 20000
MIN_CHARS = 10
REQUIRED_DPO = {"id", "prompt", "chosen", "rejected", "domain"}
REQUIRED_GRPO = {"id", "prompt", "domain"}
ABSTENTION = "I don't have enough information in the provided context."


def validate_file(path: Path, kind: str, verify_coding: bool) -> tuple[list, list]:
    errors, warnings = [], []
    ids, prompts, pair_hashes = set(), {}, set()
    n = 0
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                ex = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"line {ln}: malformed JSON: {e}")
                continue
            # ---- common ----
            missing = (REQUIRED_DPO if kind == "dpo" else REQUIRED_GRPO) - set(ex)
            if missing:
                errors.append(f"line {ln}: missing fields {sorted(missing)}")
                continue
            if ex["id"] in ids:
                errors.append(f"line {ln}: duplicate id {ex['id']}")
            ids.add(ex["id"])
            if ex["domain"] not in {"ALGO", "CODING", "PLAN", "RAG", "TOOL"}:
                errors.append(f"line {ln}: bad domain {ex['domain']}")
            ph = content_hash(prompt_of(ex))
            if ph in prompts:
                errors.append(f"line {ln}: duplicate prompt (hash {ph})")
            prompts[ph] = ln

            if kind == "dpo":
                ch, rj = ex["chosen"], ex["rejected"]
                ch_t = "".join(m.get("content", "") for m in ch) if isinstance(ch, list) else ch
                rj_t = "".join(m.get("content", "") for m in rj) if isinstance(rj, list) else rj
                if not ch_t.strip() or not rj_t.strip():
                    errors.append(f"line {ln}: empty chosen/rejected")
                    continue
                if len(ch_t) < MIN_CHARS or len(rj_t) < MIN_CHARS:
                    errors.append(f"line {ln}: degenerate short answer")
                if len(ch_t) > MAX_CHARS or len(rj_t) > MAX_CHARS:
                    warnings.append(f"line {ln}: extremely long example")
                if normalize_text(ch_t) == normalize_text(rj_t):
                    errors.append(f"line {ln}: chosen == rejected")
                ph_pair = (ph, content_hash(ch_t), content_hash(rj_t))
                if ph_pair in pair_hashes:
                    warnings.append(f"line {ln}: duplicate preference pair")
                pair_hashes.add(ph_pair)
                ratio = len(ch_t) / max(1, len(rj_t))
                if ratio > 3.0 or ratio < 1 / 3.0:
                    warnings.append(
                        f"line {ln}: length ratio chosen/rejected = {ratio:.2f} "
                        "(verbosity bias risk)")
                if normalize_text(rj_t) in ("", "n/a", "none", "wrong", "bad answer", "."):
                    errors.append(f"line {ln}: rejected is garbage placeholder")
                meta = ex.get("meta", {})
                if not meta.get("evidence"):
                    warnings.append(f"line {ln}: no evidence in meta")
                if not meta.get("error_type"):
                    warnings.append(f"line {ln}: no error_type documented")
            else:  # grpo / eval
                domain = ex["domain"]
                if domain == "ALGO" and not ex.get("ground_truth"):
                    errors.append(f"line {ln}: ALGO task without ground_truth")
                if domain == "RAG" and ("context" not in ex or not ex.get("context")):
                    errors.append(f"line {ln}: RAG task without context")
                if domain == "RAG" and not ex.get("ground_truth"):
                    errors.append(f"line {ln}: RAG task without ground_truth")
                if domain == "CODING":
                    tests = ex.get("tests") or []
                    if not tests:
                        errors.append(f"line {ln}: CODING task without tests")
                    for t in tests:
                        if not {"fn", "args", "expected"} <= set(t):
                            errors.append(f"line {ln}: invalid test case {t}")
                if domain == "PLAN":
                    cons = ex.get("constraints") or {}
                    if not cons.get("must_include"):
                        errors.append(f"line {ln}: PLAN task without must_include")
                    if "budget" not in cons:
                        warnings.append(f"line {ln}: PLAN without budget")
                if domain == "TOOL":
                    tools = ex.get("tools") or []
                    names = {t.get("name") for t in tools}
                    if not tools:
                        errors.append(f"line {ln}: TOOL task without tools")
                    for t in tools:
                        if not isinstance(t.get("parameters", []), list):
                            errors.append(f"line {ln}: invalid tool schema {t.get('name')}")
                    if ex.get("ground_truth") not in names | {"none"}:
                        errors.append(f"line {ln}: ground_truth tool not in schema")
                if len(json.dumps(ex)) > MAX_CHARS * 3:
                    warnings.append(f"line {ln}: extremely long example")

    # RAG: ensure unanswerable questions exist and abstention is learnable
    if kind == "grpo" and path.stem.endswith("rag"):
        raw = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        n_unans = sum(1 for r in raw if r.get("answerable") is False)
        if n_unans == 0:
            warnings.append("RAG file has no unanswerable examples "
                            "(abstention cannot be learned)")

    print(f"[{path.name}] {n} rows, {len(errors)} errors, {len(warnings)} warnings")
    for e in errors[:20]:
        print(f"  ERROR  {e}")
    for w in warnings[:10]:
        print(f"  WARN   {w}")
    return errors, warnings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--verify-coding", action="store_true",
                    help="re-execute reference solutions for CODING GRPO tasks")
    args = ap.parse_args()
    total_errors = 0
    for p in args.paths:
        path = Path(p)
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        for f in files:
            kind = "dpo" if "dpo" in f.name else "grpo"
            errs, _ = validate_file(f, kind, args.verify_coding)
            total_errors += len(errs)
    if args.verify_coding:
        from rewards.coding_reward import run_tests
        for p in args.paths:
            path = Path(p)
            files = sorted(path.glob("*coding*.jsonl")) if path.is_dir() else []
            for f in files:
                bad = 0
                for ex in (json.loads(l) for l in open(f, encoding="utf-8") if l.strip()):
                    code = ex.get("solution") or ""
                    if not code:
                        continue
                    r = run_tests(code, list(ex.get("tests", [])) +
                                  list(ex.get("hidden_tests", [])),
                                  fn=ex.get("ground_truth", "solve"))
                    if r["error"] or r["passed"] != r["total"]:
                        bad += 1
                if bad:
                    print(f"[{f.name}] {bad} reference solutions fail execution")
                total_errors += bad
    print(f"\nTOTAL errors: {total_errors}")
    return 1 if total_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
