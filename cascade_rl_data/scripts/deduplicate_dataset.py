#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deduplication: exact hash -> normalized hash -> semantic similarity.

Layers:
  1. exact duplicate of full normalized example (rare)  -> drop
  2. normalized prompt hash (whitespace/punct/case-free) -> drop
  3. near-duplicate: 5-word shingle Jaccard >= --threshold (default 0.85)
     via an inverted index on shingles (no external deps)
  4. optional semantic layer: embeddings via sentence-transformers
     (only with --embeddings; cos-sim >= 0.95 -> near-dup)

Cross-set contamination check (train vs evaluation): runs the same pipeline
against an --against file and reports (but does not delete) overlaps — training
prompts must NEVER collide with evaluation prompts.

Usage:
  python scripts/deduplicate_dataset.py datasets/dpo/dpo_all.jsonl --write
  python scripts/deduplicate_dataset.py datasets/grpo/grpo_all.jsonl \
      --against datasets/evaluation/test_all.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generators.common import normalize_text, content_hash, prompt_of  # noqa: E402


def shingles(s: str, k: int = 5) -> set[str]:
    w = normalize_text(s).split()
    if len(w) < k:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedup(rows: list, threshold: float, use_embeddings: bool) -> tuple[list, list]:
    """Returns (kept_rows, removed_report)."""
    removed = []
    seen_exact, seen_hash = set(), set()
    kept = []
    inv_index: dict[str, list[int]] = {}

    embeddings = None
    if use_embeddings:
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            emb = model.encode([prompt_of(r) for r in rows],
                               batch_size=128, show_progress_bar=False,
                               normalize_embeddings=True)
            embeddings = emb
        except ImportError:
            print("sentence-transformers not installed — skipping semantic layer")

    for i, row in enumerate(rows):
        p = prompt_of(row)
        nrm = normalize_text(p)
        h = content_hash(p)
        # layer 1+2
        if h in seen_hash:
            removed.append({"index": i, "id": row.get("id"), "reason": "normalized_hash_dup"})
            continue
        # layer 3: near-dup via shingle inverted index (candidate lookup)
        sh = shingles(p)
        cand: set[int] = set()
        for s in sh:
            for j in inv_index.get(s, []):
                cand.add(j)
        near = None
        for j in list(cand)[-64:]:  # cap comparisons
            if j >= len(kept):
                continue
            kj = kept[j]
            if jaccard(shingles(prompt_of(kj)), sh) >= threshold:
                near = kj
                break
        if near is None and embeddings is not None:
            import numpy as np
            sims = embeddings[:len(kept)] @ embeddings[i] if kept else []
            for j in np.argsort(sims)[::-1][:8]:
                if sims[j] >= 0.95:
                    near = kept[int(j)]
                    break
        if near is not None:
            removed.append({"index": i, "id": row.get("id"),
                            "reason": "near_duplicate", "dup_of": near.get("id")})
            continue
        for s in sh:
            inv_index.setdefault(s, []).append(len(kept))
        seen_hash.add(h)
        kept.append(row)
    return kept, removed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--against", help="cross-contamination check file (e.g. evaluation)")
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--embeddings", action="store_true")
    ap.add_argument("--write", action="store_true", help="overwrite file with deduped rows")
    args = ap.parse_args()

    path = Path(args.path)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    kept, removed = dedup(rows, args.threshold, args.embeddings)
    print(f"{path.name}: {len(rows)} rows -> {len(kept)} kept, {len(removed)} removed")
    for r in removed[:15]:
        print(f"  removed {r}")
    if args.write and removed:
        with open(path, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"rewrote {path} with {len(kept)} rows")

    if args.against:
        against_rows = [json.loads(l) for l in open(args.against, encoding="utf-8")
                        if l.strip()]
        against_hashes = {content_hash(prompt_of(r)) for r in against_rows}
        overlap = [r for r in kept if content_hash(prompt_of(r)) in against_hashes]
        print(f"cross-set exact overlaps with {args.against}: {len(overlap)}")
        # near-dup check (bounded)
        if overlap:
            for r in overlap[:10]:
                print(f"  CONTAMINATION: {r.get('id')}")
            return 2  # signal contamination
        # bounded near-dup scan
        sh_a = [shingles(prompt_of(r)) for r in against_rows[:2000]]
        near = 0
        for r in kept[:2000]:
            s = shingles(prompt_of(r))
            for sa in sh_a:
                if jaccard(s, sa) >= 0.9:
                    near += 1
                    break
        print(f"near-dups (>=0.9 jaccard) against first 2000 eval rows: {near}")
        return 1 if near else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
