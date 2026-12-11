# dataset_glm v1.1 — independently audited dataset

Produced by a deep semantic and executable audit of dataset_glm v1 (1000 examples, 200 per domain).

**Result: 997 retained / 72 fixed / 3 removed. Verdict: `READY_FOR_QLORA`** (997 SFT-ready, 971 GRPO-ready).

## Files

| File | Contents |
|---|---|
| `ALGO-0001.jsonl` | 197 verified algorithm examples (3 benchmark-clone contaminants removed) |
| `CODING-0001.jsonl` | 200 verified coding examples |
| `PLAN-0001.jsonl` | 200 verified planning examples (constraint tables + arithmetic recomputed) |
| `RAG-0001.jsonl` | 200 verified RAG examples (verbatim evidence checks, abstentions verified genuine) |
| `TOOL-0001.jsonl` | 200 verified tool-use trajectories (all arithmetic recomputed) |
| `removed.jsonl` | 3 removed examples with reasons + evidence (all LeetCode rename-level contamination) |
| `fixed.jsonl` | 72 before/after fix records with re-validation methods |
| `audit_records.jsonl` | 1000 per-example audit records (decision, severity, confidence, validation method, difficulty recalibration, training_value) |
| `audit_report.json` | Aggregate statistics and quality gates |

## Audit method

- All ALGO/CODING solutions re-executed with provided tests; independent brute-force oracles written from problem statements, cross-checked on 100–300 randomized inputs per example; ~400 additional adversarial probes (coding pitfalls).
- RAG: claim-level entailment, byte-exact evidence-quote verification, all 28 `answerable=false` abstentions verified as genuinely missing information.
- TOOL: trajectory reconstruction, schema conformance, call/result pairing, recomputation of every intermediate and final figure.
- PLAN: explicit constraint tables, dependency-DAG checks, budget/calendar recomputation.
- All 72 fixes re-validated after correction; final set re-executed with 0 failures.

Severity totals: 7 CRITICAL (3 removed, 4 fixed+re-validated) / 11 HIGH / 30 MEDIUM / 49 LOW.
