# CALIBRATION REPORT

**Project**: synthetic SFT dataset for QLoRA fine-tuning of `unsloth/Qwen3.5-9B`
**Scope of this report**: validator v2 rollout, re-audit of the existing 750+250 examples,
independent validation results, repairs, and readiness gate for Wave 1.

---

## 1. PRINCIPLE ENFORCED: GENERATION != VALIDATION

The pipeline now separates generation from acceptance. No example is `accepted` because the
generator claimed it is correct. Acceptance requires passing an independent adversarial
validation stack:

```
Generator (subagents, fresh context)
    v  raw candidate
Schema validation            (deterministic, validator_v2.py)
Dedup / near-duplicate       (exact hash + text similarity >0.80 + entity-swap normalization)
Execution                    (solution + tests actually executed in a subprocess)
Independent validator        (adversarial LLM validators with fresh context, separate from
                              generators; for coding/algorithms they write and RUN their own
                              probes, counterexamples and brute-force references)
Category-specific checks     (RAG entailment, tool FSM, planning fact classification)
Quality / consistency        (complexity claims vs code, numerical recomputation)
    |-- accepted    (all critical checks pass)
    |-- rejected    (high-severity failure)
    +-- needs_review (unresolved uncertainty; NEVER enters training set)
```

Every record carries a `validation` block with per-check flags, typed failures
(type/severity/description) and warnings. Originals are never silently overwritten: rejected
examples keep their ids, corrected replacements carry a `_v2` suffix and live in separate
files; originals remain available for audit.

## 2. WHAT THE INDEPENDENT VALIDATORS CHECK (per category)

**coding**: solution actually solves the task (probes executed, ~7,000 fuzz cases in one
validator run); tests inside the stated input contract (test_spec_mismatch); tests pin the
behavior (mutant-survival checks, e.g. slugify trailing-dash case); explanation/code
consistency; harness-robustness (pickling/exec-style execution).

**algorithms**: independent brute-force references written FROM the problem statement and
cross-checked on 100-250 randomized small inputs per example (thousands of cases overall);
complexity claims vs implemented algorithm (incl. timing at constraint scale); benchmark-clone
identification (specific-task renames rejected; classic techniques on original scenarios
allowed); reasoning correctness; every embedded assert re-evaluated against the reference.

**RAG**: claim-level entailment — each factual claim of the answer marked
SUPPORTED / CONTRADICTED / UNSUPPORTED strictly against the supplied documents (derived
arithmetic on stated numbers counts as supported; outside knowledge and ungiven
currencies/units do not); answerable-flag correctness (no over-refusal, no hallucination);
conflict resolution only via scenario-stated priority rules; evidence quotes verified as
verbatim substrings.

**tool_use**: strict state machine — argument JSON-schema conformance (required, types,
enums, no undeclared keys), no invented results (every assistant claim traceable to a
tool_result or the user request), trajectory validity (next action possible given prior
results), error/empty-result handling (retry differently / alternative / clarify / report
failure — never pretend success), unnecessary-call avoidance, final_answer grounded in
obtained data. Designed invalid-argument scenarios are recognized and kept.

**planning**: fact classification (scenario_fact / derived_fact / model_estimate /
external_fact — unpermitted external facts rejected); arithmetic recomputation (budgets,
durations, percentages, capacities — e.g. 186 scripted arithmetic/calendar checks in one
validation run); dependency DAG acyclicity and necessity; deadline/budget fit; resource
existence; infeasibility detection (blocker arithmetic + unblock path, no fake plans).

## 3. VALIDATOR BUGS FOUND AND FIXED DURING CALIBRATION

The first strict run rejected 100% of examples — this triggered a validator audit
(per instruction #23), which found and fixed:

1. **duplicate-id false positive** — `id in Counter` is true for count==1; now `count > 1`.
2. **undefined-name false positives** — tests are multi-line strings with definitions
   persisting across test strings; definitions via AugAssign/AnnAssign, for/comprehension
   targets, walrus, except-handlers, `with ... as`, lambda/function parameters were not
   collected. Fixed by parsing the solution+tests concatenation as one unit; residual
   static-only signals downgraded to warnings (execution layer is the authoritative gate for
   NameErrors — closures with forward references are legal).
3. **vacuous-test false positives** — bare truthiness asserts (`assert bad_type`) are
   meaningful; only literal `assert True/1/0/None/''` are vacuous.
4. **complexity heuristic false positives** — `O(n log n)` was parsed as `O(n)`; log factor
   now recognized; loop-depth threshold raised to 3.
5. **[intentional]-tag mismatch** — designed invalid-argument scenarios were flagged as
   schema violations; now recognized as warnings.
6. **judge over-strictness corrected** — benchmark-clone detection required naming a
   SPECIFIC renamed task (generic classic techniques on original scenarios are not clones);
   RAG derived arithmetic counts as supported; flawed verdicts require an executable
   counterexample repro, which the pipeline re-runs (unreproduced claims degrade to
   needs_review).
7. **id normalization** — one validator wrote ids without zero-padding; verdict mapping now
   normalizes (`coding_000151` -> `coding_0000151`).

## 4. RE-AUDIT RESULTS (1,000 examples: 750 wave-0 + 250 second calibration)

| Batch | Gen | Accepted | Rejected | Needs review | Rate | Main failure categories |
|---|---|---|---|---|---|---|
| CODING-0001 | 150 | 142 | 7 | 1 | 0.947 | correctness (7 repro-confirmed bugs) |
| ALGO-0001 | 150 | 121 | 28 | 1 | 0.807 | **contamination 14**, recursion crashes 10, complexity 2 |
| RAG-0001 | 150 | 148 | 2 | 0 | 0.987 | unsupported claims (weight/currency) |
| TOOL-0001 | 150 | 124 | 23 | 3 | 0.827 | invented facts 7, wrong arithmetic, protocol issues |
| PLAN-0001 | 150 | 130 | 20 | 0 | 0.867 | unmarked estimates, arithmetic slips, resource violations |
| CODING-0002 | 50 | 48 | 2 | 0 | 0.96 | untested contract bug (semver), missing coverage |
| ALGO-0002 | 50 | 37 | 13 | 0 | 0.74 | **contamination 10**, recursion 1, complexity 2 |
| RAG-0002 | 50 | 50 | 0 | 0 | 1.0 | — (passed clean) |
| TOOL-0002 | 50 | 49 | 1 | 0 | 0.98 | misstated derived figure |
| PLAN-0002 | 50 | 49 | 1 | 0 | 0.98 | unmarked pace assumption |
| **Total** | **1000** | **898** | **97** | **5** | **0.898** | |

Key finding: the first-wave 150/150 acceptance (wave 0) was indeed a validator artifact. The
independent validators found **24 benchmark clones** in algorithms (rename-level copies of
LeetCode 946/69/692/215/518/322/1143/189/56/1004/834/207/1192/1696/340/209/323/70/1310/327,
rod cutting, activity selection, job sequencing, connect-ropes), 11 repro-confirmed solution
bugs (deep-recursion crashes, empty-input crashes, a mod-1 corner case, semver numeric-id
comparison), invented tool facts, and unmarked planning estimates.

## 5. REPAIRS (_v2 REPLACEMENTS)

102 corrected/original replacements were produced (originals untouched, ids suffixed `_v2`,
stored in `dataset/<category>/replacements_v2.jsonl`):

| Category | v2 count | Content |
|---|---|---|
| coding | 10 | 7 bug fixes (deep-copy semantics, cache bypass, deadlock, numeric length checks, error-message contract, grammar, path sorting) + 2 test fixes |
| algorithms | 42 | 24 original de-cloned problems (same technique, materially different shape, brute-force verified), 13 iterative rewrites of recursion crashes, 2 complexity-claim fixes, 3 verified-honest claim keepers |
| rag | 2 | unsupported-claim removals (bicycle weight, currency) |
| tool_use | 27 | invented-fact removals, corrected arithmetic, protocol-compliant trajectories |
| planning | 21 | estimates marked/constraint-ified, arithmetic corrected, resources respected |

All 102 pass structural + execution gates; the algorithm replacements were additionally
brute-force cross-checked (1,000 random cases per fixed entry); tool/plan replacements pass
mechanical recomputation checks; the corrected RAG answers re-verified for entailment.

**Training pool after repairs: 998 usable examples** (898 accepted originals + 100 tracked
v2 replacements; 2 of the 5 needs_review items are covered by v2, 3 remain quarantined).

## 6. READINESS GATE FOR WAVE 1

```
[x] validator separates generation and acceptance
[x] existing 750 re-audited (plus 250 fresh = 1,000 total)
[x] coding execution works (every solution+tests executed)
[x] algorithm oracle works (brute-force references, 100-250 random cases/example)
[x] RAG entailment check works (claim-level SUPPORTED/CONTRADICTED/UNSUPPORTED)
[x] tool FSM validation works (schema, invented results, trajectory validity)
[x] planning fact/estimate separation works
[x] numerical consistency checks work (recomputation)
[x] duplicate detection works (exact + near-dup + entity-swap)
[x] contamination checks work (24 clones found and replaced — proves the check bites)
[x] 250 fresh calibration examples generated and validated
[x] no critical validator bugs outstanding (7 found and fixed during calibration)
```

**VERDICT: calibration gate PASSED.** The pipeline is ready for Wave 1 (~25k candidates at
~200/batch) with the same strict gates. Target remains ~20,000 accepted examples; the wave-0+
calibration data suggest acceptance will land in the 75-90% range, so the candidate reserve
may need to grow beyond 26k — generation volume will be scaled to hit 20k accepted, never by
lowering the validator.

## 7. ARTIFACTS

- Training pool (calibration): `dataset/training_pool_calibration.jsonl` (998 examples)
- Per-batch accepted exports: `dataset/<category>/<BATCH>.jsonl`
- v2 replacements: `dataset/<category>/replacements_v2.jsonl`
- Per-example validation records: `reaudit/<BATCH>_reaudit.jsonl`
- Per-batch reports: `reaudit/<BATCH>_reaudit_report.json`
- Machine summary: `reaudit/calibration_summary.json`
- Originals of rejected examples preserved in `scripts/data/*.py` (audit trail)
