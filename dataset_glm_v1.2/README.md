# dataset_glm_v1.2

Extended, machine-verified SFT dataset built on top of the audited `dataset_glm_v1.1` corpus.
**Final verdict: READY_WITH_MINOR_FIXES** (17/18 quality gates PASS, 1 advisory accepted-by-design, 0 failures).

## Headline numbers

| Metric | Value |
|---|---|
| Final samples | **1,983** (997 v1.1 + 986 new, 2 removed) |
| Domains | ALGO 405 / CODING 406 / PLAN 356 / RAG 356 / TOOL 460 |
| Difficulty | easy 19.6% / medium 51.3% / hard 23.2% / very_hard 6.0% |
| Training value (new samples) | all >= 3 (3: 261, 4: 429, 5: 296; 2 tv=2 records removed) |
| Splits | train 1,785 (90.0%) / validation 99 (5.0%) / test 99 (5.0%) |
| Exact duplicates | 0 |
| Near duplicates (Jaccard >= 0.85) | 0 |
| Semantic clusters spanning splits | 0 (1,931 clusters, all split-pure) |
| Full re-execution | 405/405 ALGO + 378/378 runnable CODING samples pass |

Quality bar: under 2,000 samples was accepted deliberately (spec: "1,850 excellent is better than 2,000 with weak samples"); every sample passed machine verification.

## Files

- `ALGO-0001.jsonl`, `CODING-0001.jsonl`, `PLAN-0001.jsonl`, `RAG-0001.jsonl`, `TOOL-0001.jsonl` — full corpus per domain, native task schema (problem/task/goal/question/user_request + solution/plan/answer/trajectory + audit metadata), each record carries its `split`.
- `train.jsonl`, `validation.jsonl`, `test.jsonl` — SFT-ready format: `{"messages": [...], "metadata": {...}}` with all provenance fields outside the message list.
- `removed.jsonl` — dropped samples with reasons (2 records, training_value <= 2).
- `audit_records.jsonl` — one provenance record per final sample: origin, source slice, subskill, difficulty, training_value, split, declared validation methods, applied fixes.
- `audit_report.json` — assembly protocol, distributions, dedup/diversity stats, 18 gate results, verdict.

## What was added in v1.2

19 builder slices x 52 samples (988 generated, 986 kept), each produced by a self-contained
builder script that refuses to write output unless every sample passes its machine checks
(exit non-zero otherwise). Coverage was driven by a gap matrix computed over the 997 v1.1 samples:

- **ALGO-A..D** (208): DP state machines and unusual states, greedy exchange arguments, shortest
  path with states, heaps, intervals, streaming, randomized, DSU, segment trees/Fenwick, tries,
  bitwise, bipartite matching, amortized analysis, proof-style tasks. Each sample: independent
  brute-force oracle + >= 150 randomized cross-checks + complexity assertions.
- **CODING-A..D** (208): decorators, context managers, generators, typing, asyncio, threading,
  resource leaks, numpy/pandas/SQL, pytest, FastAPI, performance vectorization, LLM context
  budgeting. Every sample executed; bug-diagnosis samples ship real buggy code that actually
  fails before the fix.
- **PLAN-A..C** (156): dependency DAGs / critical path, capacity planning, GPU allocation,
  DR RTO/RPO, incident response, rollouts, vendor dependencies. All numbers computed by code
  and re-computed through a second independent code path; infeasibility proven by enumeration.
- **RAG-A..C** (156): multi-document QA, multi-hop, numerical aggregation across docs,
  conflicting evidence, versioned documents, unanswerable refusals (with machine-proven absence),
  citation precision. Evidence strings verified verbatim inside the cited document.
- **TOOL-A/B (late), C, D, E** (260): parallel calls, stopping decisions, no-call direct answers,
  read-before-write, verification chains, error recovery, **and the two late slices** built to
  close the `tool_0001001-0001104` gap: conflicting tool results, tool selection under distractors,
  output-referencing chains, nested schema arguments, pagination/truncation, stateful
  write-then-read-back, batch-vs-individual, datetime windows, mid-trajectory follow-ups.
  Tool results are never invented: every identifier is grounded in encoded world state and
  re-checked by the builder verifier.

## Recovery record (v1.1 corpus)

The repository tree previously contained only the v1.1 README, audit report and removed list;
the five domain JSONL files, `fixed.jsonl` and `audit_records.jsonl` were missing from the repo
while intact locally. This release restores all of them from the verified local copy — nothing
was regenerated or fabricated. Provenance: v1.1 audit (phase 1 pool 1,000 -> 997 kept, 3 removed,
72 fixed) recorded in the v1.1 audit files shipped alongside.

## Assembly protocol

1. v1.1 corpus loaded as-is (997 samples, previously machine-audited).
2. 19 verified slices appended; global structural validation, exact + near-duplicate scan and
   template-diversity measurement run over the union.
3. Normalization fixes applied with full audit trail (in `audit_report.json`):
   - 52 PLAN-A records: `grpo_suitable` type corrected int -> boolean (all had passed checks).
   - 11 ALGO samples: missing stdlib imports added to solutions (mechanical, re-verified by execution).
   - 3 ALGO samples: test-harness helpers (`_is_subseq`, `_time_call`) made self-contained in tests.
   - 1 CODING sample: flaky thread-wakeup assertion replaced with a deterministic equivalent,
     re-verified over 6 repeated executions.
4. Semantic-cluster split blocking: same `pattern_id` + text-similarity >= 0.60 union-find;
   whole clusters assigned to a single split (deterministic seed 1234); per-domain ~5% val/test.
5. SFT message conversion per domain (system prompt carries tool schemas for tool_use;
   assistant `tool_calls` + `tool` role messages for trajectories; multi-turn user follow-ups preserved).
6. 18 quality gates executed, including FULL re-execution of every ALGO sample and every
   runnable CODING sample (multi-file solutions materialized to disk; narrative/SQL/perf forms
   builder-verified and skipped), verbatim evidence checks for all RAG samples, trace-integrity
   checks for all TOOL samples.

## Accepted task-form deviations (documented, not defects)

- 20 CODING samples with empty `tests`: predict-the-output / SQL FIX-WRITE / performance
  vectorization forms whose correctness was verified by builder execution (script output,
  sqlite result sets, differential timing).
- 8 CODING solutions are explanatory narratives (predict-output answers) rather than code.
- 3 CODING solutions embed multiple files via `# --- file: name ---` markers (module/package
  exercises); verified by materializing the files.
- PLAN `pattern_id` values are scenario-family tags: PLAN-A/C intentionally reuse a family id
  across fully distinct instances (text p90 similarity 0.124; 0 near-duplicate pairs). This is
  the single advisory (G9) in the gate report, disposition: accepted by design.

## Reproducibility

Pipeline scripts: `scripts/v12_coverage_map.py` (gap matrix), `scripts/audit_work/v12_gen/build_*.py`
(19 slice builders with embedded verifiers), `scripts/v12_validate_global.py` (global validation),
`scripts/v12_repair.py` (verified mechanical repairs), `scripts/v12_assemble.py` (assembly),
`scripts/v12_runner.py` + `scripts/v12_gates.py` (quality gates), `scripts/v12_triage.py` (failure triage).
