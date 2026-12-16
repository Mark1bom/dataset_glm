# Cascade RL pipeline upgrade — v2 (2026-12-15)

Upgrade of the dataset pipeline for `LadiesMan69/qwen3-4b-sft-cascadeRL`
(SFT -> DPO -> GRPO). Audit-driven, backward compatible with the v1 data
schema. See `reports/evaluation_report.md` for the resulting numbers.

## 1. RAG verifier v2 (`rewards/rag_reward.py`)

| component | v1 | v2 |
|---|---|---|
| token F1 | `set()` overlap (bug) | multiset `Counter` F1 |
| numbers | substring `"350" in ctx` (matches "1350") | value-level canonicalization (`$20M` == `20 million`, `10.0`==`10`, ISO dates atomic), scale-suffix aware |
| grounding | global numeric/entity ratio | claim-level: SUPPORTED / UNSUPPORTED / CONTRADICTED per claim |
| hallucination | cap only if groundedness < 0.5 | per-number penalty + hard caps (0.45 / 0.25), per-entity penalty; lexical similarity can no longer hide one wrong number |
| two-hop answers | n/a | derived-number support: `a±b`, `a*b`, `a/b` of numbers stated in the claim pass (correct computed answers are not flagged) |
| contradiction | none | negation-flip detection + hard cap 0.15 |
| abstention | 2 classes | 3 classes: answerable / unanswerable / contradictory context (`answerable` may carry `{"contradictory": true}`) |
| weights | hardcoded | configurable via `configs/cascade_rl.yaml: rag_reward` |

Public API kept: `rag_score`, `rag_reward`, `token_f1`, `groundedness`,
`ABSTENTION`. New: `rag_reward_detailed` (component breakdown), `split_claims`,
`classify_claim`, NLI hook via `config["claim_verifier"]`.

## 2. Stateful TOOL environment (`environments/tool_environment.py`)

* `EnvironmentState`: flights (price/seats), hotels (rooms), weather, rates,
  quotes, calendar events, bookings, search results, call log, rate-limit
  counters, fault injection, phase machine (INITIAL -> RESULTS_AVAILABLE -> BOOKED).
* Dependency validation: `book_flight/hotel`, `delete_event` require ids from a
  prior successful search/create IN THE SAME EPISODE -> `book_flight(flight_id="FAKE123")`
  = `dependency_not_met`.
* Realistic errors: `invalid_id`, `missing_parameter`, `item_unavailable`,
  `already_booked`, `duplicate_action`, `conflicting_parameters`, `rate_limit`,
  `api_timeout` (deterministic fault injection), `not_authorized`, `unknown_tool`.
* Legacy flat env dicts from v1 datasets are normalized automatically.
* Retry-after-failure is legitimate (not a duplicate) — error recovery works.

## 3. TOOL reward v2 (`rewards/tool_reward.py`)

Replays ALL calls through the environment. Multi-step via
`expected_sequence`. Composition: format 0.10 + tool 0.25 + args 0.30 +
execution 0.15 + hygiene 0.20; penalties: unnecessary/duplicate calls
-0.10 each (capped), hallucinated calls -0.20, dependency violations -0.15 AND
hard cap 0.45 (unearned state can never score high), error-recovery bonus +0.10.

## 4. General QA domain (`rewards/qa_reward.py`, `scripts/generators/gen_qa.py`)

New domain `QA` (additive; `DOMAINS_ALL = DOMAINS + ["QA"]`): arithmetic word
problems, date arithmetic, unit conversion, curated stable facts, instruction
following (machine-checked constraints), concept explanations (rubric
keywords). Deterministic verifier; refusal capped low on answerable questions.

## 5. SFT-generated DPO (`scripts/generate_sft_dpo.py`)

```
task pool -> K=4 candidates from the SFT model (gpu backend, unsloth+vLLM)
          -> verifiable domain rewards
          -> chosen = best; rejected = strictly worse, plausible
          -> gates: min_reward_gap=0.15, min_chosen_reward per domain
                    (CODING 1.0 = all tests pass, RAG 0.7, TOOL 0.8, ALGO 0.8,
                     PLAN 0.7, QA 0.6)
          -> candidates_*.jsonl + pairs_*.jsonl + stats_report.json
```

* `--backend mock`: deterministic pilot without GPU (clearly marked `mock`;
  validates gates/guards/statistics plumbing, NOT real SFT behaviour).
* Data layout: `datasets/dpo/{synthetic,sft_generated,combined}`; mixture via
  `--build-combined` (fractions in config; re-tune after a real GPU pilot).
* Contamination: hard-skip of any evaluation prompt overlap (re-verified per
  written pair), GRPO-train overlap reported + `--disjoint-grpo-out` writes a
  disjoint GRPO train copy.

**Found and fixed pre-existing leakage**: v1 `grpo_train.jsonl` had 5 prompts
identical to evaluation tasks; v1 DPO train/validation had 5 more. Cleaned
copies: `grpo_train_clean.jsonl`, `dpo_train_clean.jsonl`,
`dpo_validation_clean.jsonl` (the v1 split reports used a weaker hash).

## 6. Evaluation suite

* `scripts/evaluate_rewards.py` — labeled good/bad/hack probes per domain; ALL
  domains PASS (hack probes score low: RAG 0.45, TOOL 0.17, QA 0.59, PLAN 0.0).
* `scripts/evaluate_cascade.py` — full report:
  `reports/evaluation_report.md`.
* PLAN reward fix: hard violation factor `max(0.35, 1 - 0.3 * n_violations)` —
  a well-formatted plan violating a real constraint no longer scores ~0.94.
* Fixed a latent v1 bug in ALL reward wrappers: scalar kwargs
  (`constraints={...}`, `env={...}`, `context="..."`) were zipped by
  dict-keys/string-chars in single-example calls (`rewards/_utils.broadcast`).

## 7. Regression gates

Targets NOT changed to obtain PASS. `rebaseline_required: ["RAG"]` — verifier
v2 changed the faithfulness scale; re-measure the SFT checkpoint with v2
before comparing against `sft_ref: 0.80`.

## 8. Tests (109 total, all passing)

```
python tests/test_rag_reward.py        # 30 — spec's 8 RAG scenarios + anti-hack
python tests/test_tool_environment.py  # 31 — state, dependencies, errors, reward
python tests/test_dpo_generation.py    # 16 — QA reward, pair gates, guards
python rewards/test_rewards.py         # 32 — legacy suite (kept passing)
python scripts/evaluate_rewards.py     # verifier gates, all PASS
```

## 9. Pilot (mock backend, 100 prompts/domain, K=4)

496 pairs from 584 prompts; separation 69–100% by domain; chosen mean 0.89–1.0,
gaps 0.32–1.0; contamination vs evaluation 0 in outputs. Real candidate
statistics require the GPU run:

```
python scripts/generate_sft_dpo.py --backend gpu \
    --tasks datasets/grpo/grpo_pilot_pool.jsonl --out datasets/dpo/sft_generated
```

## 10. Not in git yet (sandbox has no git credentials)

Large artifacts live locally: legacy `datasets/` (~140 MB), `combined_all/train`,
`grpo_train_clean.jsonl` (11 MB), `dpo_train_clean.jsonl` (9.4 MB). Push them
from a machine with credentials; the cleaned train files can be regenerated
from any checkout with the filter described in section 5.
