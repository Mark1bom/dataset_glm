# dataset_glm

Machine-verified SFT dataset for GLM fine-tuning. See `dataset_glm_v1.2/README.md` for the current release (1,983 samples, verdict READY_WITH_MINOR_FIXES) and `dataset_glm_v1.1/README.md` for the audited base corpus.

## Layout

- `dataset_glm_v1.1/` - audited base corpus (997 samples across ALGO/CODING/PLAN/RAG/TOOL).
- `dataset_glm_v1.2/` - extended release: full corpus per domain (native task schema), SFT-ready `train/validation/test.jsonl` (messages + metadata), `removed.jsonl`, `audit_records.jsonl`, `audit_report.json` (18 quality gates).
- `dataset/`, `reaudit/`, `reports/` - historical v1.0-era working artifacts kept for provenance.
