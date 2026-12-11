# dataset_glm — synthetic SFT dataset for QLoRA fine-tuning of Qwen-class models

Five domains: **ALGO** (algorithms), **CODING**, **PLAN** (planning), **RAG**, **TOOL** (tool use).

## Structure

- `dataset/` — v1 data: per-category batches (`<CAT>-0001.jsonl` wave-0, `<CAT>-0002.jsonl` calibration), corrected replacements (`replacements_v2.jsonl`), and the assembled `training_pool_calibration.jsonl`
- `reaudit/` — per-example validation records (`<BATCH>_reaudit.jsonl`), per-batch reports, `calibration_summary.json`, `CALIBRATION_REPORT.md`
- `reports/` — per-batch generation reports and `ledger.jsonl`
- `dataset_glm_v1.1/` — **audited version** (independent deep audit: 1000 → 997 retained, 72 fixed, 3 removed; verdict `READY_FOR_QLORA`)

## Quality pipeline

Generation ≠ validation: three-state acceptance (accepted / rejected / needs_review), execution of every solution+tests, brute-force oracle cross-checks (algorithms), claim-level entailment (RAG), tool-trajectory FSM + arithmetic recomputation (TOOL), constraint tables + calendar arithmetic (PLAN).

See `reaudit/CALIBRATION_REPORT.md` and `dataset_glm_v1.1/audit_report.json` for details.
