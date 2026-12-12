# Delivery status — dataset_glm release

Honest inventory of what is on this repository and how the remaining artifacts are delivered.
Last updated: 2026-12-12 (dataset_glm_v1.2 release).

## dataset_glm_v1.2/ — RELEASED (verdict: READY_WITH_MINOR_FIXES)

| File | On repo | Notes |
|---|---|---|
| `README.md` | yes | verdict, distributions, assembly protocol, recovery record |
| `audit_report.json` | yes | 18 gates: 17 PASS, 1 ADVISORY (G9, accepted by design), 0 FAIL |
| `removed.jsonl` | yes | 2 records (training_value <= 2) |
| `make_splits.py` | yes | deterministic split rebuilder |
| `PUSH_MANIFEST.json` | yes | sha256 pins for 4 artifact-packaged files |
| `reassemble.py` | yes | restores originals from `.gz.b64`, checksum-verified |
| `split_assignments.json.gz.b64` | yes | artifact for `split_assignments.json` (50,042 B) |
| `audit_records.jsonl.gz.b64` | yes | artifact for `audit_records.jsonl` (535,905 B) |
| `validation.jsonl.gz.b64` | yes | artifact for `validation.jsonl` (99 samples, 248,502 B) |
| `test.jsonl.gz.b64` | yes | artifact for `test.jsonl` (99 samples, 268,575 B) |
| `train.jsonl` | bundle | 1,785 samples; too large for the push channel |
| 5 domain files `*-0001.jsonl` | bundle | full corpus per domain, native schema |

After cloning, `python3 reassemble.py .` inside `dataset_glm_v1.2/` restores `split_assignments.json`,
`audit_records.jsonl`, `validation.jsonl` and `test.jsonl` byte-exactly (each SHA-256 verified).

Why artifacts: the GitHub MCP push channel available for this project transmits file content
through the assistant context, which caps reliably-verifiable pushes at roughly 20 KB.
Multi-hundred-KB JSONL files ship as `base64(gzip(original))` folded at 76 chars with a
SHA-256 pin per file; `reassemble.py` restores them byte-exactly and refuses any checksum
mismatch. Files marked `bundle` are delivered complete in `dataset_glm_v1.2_push_bundle.zip`
(build workspace) and are pushed as artifacts as budget allows in follow-up sessions.

## dataset_glm_v1.1/ — RESTORATION IN PROGRESS

The tree previously contained only `README.md`, `audit_report.json`, `removed.jsonl`; the five
domain JSONL files, `fixed.jsonl` and `audit_records.jsonl` had gone missing from the repo while
intact in the build workspace. Nothing was regenerated: `PUSH_MANIFEST.json` now pins the SHA-256
of all 7 originals from the verified local copy, `reassemble.py` is in place, and the `.gz.b64`
artifacts land progressively (each ~80-215 KB base64). The complete recovery set is available as
`dataset_glm_v1.1_recovery_bundle.zip` from the build workspace.

## Verification

After cloning, run inside `dataset_glm_v1.2/` (and `dataset_glm_v1.1/`):

    python3 reassemble.py .

It prints `RESTORED <file> (sha256 verified)` per artifact and exits non-zero on any mismatch.
