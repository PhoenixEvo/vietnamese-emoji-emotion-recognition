# 02 — Reviewer 03 Handoff Package Verification

**Audit Date:** 2026-12-06  
**Primary Archive Inspected:** `C:\Users\Admin\Downloads\EmoViS_R3_handoff_submit.zip` (`981,192` bytes)  
**Archive SHA-256:** `9ba010089178f9bbdee5b145e94c47b966cc1b378f8202557a65402ac5982d02`  
**Duplicate Local Copy Verified:** `c:\Users\Admin\Documents\FUTURE\NLPR\Project\EmoViS_R3_ban_giao_20261202\` (all `6` files match the ZIP members byte-for-byte).  
**Extraction Policy:** Inspected and extracted strictly into an isolated scratch directory outside the repository; zero repository files were overwritten.

---

## 1. Top-Level Archive Integrity (`SHA256.json`)

The top-level folder `EmoViS_R3_ban_giao_20261202/` inside `EmoViS_R3_handoff_submit.zip` contains **6 files** (`62` total entries when recursively expanding nested ZIPs). Comparing against `SHA256.json`:

| File | Size (bytes) | Actual SHA-256 | Declared in `SHA256.json` | Status |
|---|---:|---|---|---|
| `EmoViS_Reviewer3_revised.pdf` | 490,695 | `e6fa51c58ac3516ba34522415bd28ec0e38eb14a5ad9dc56ec7e5dcf2e07f1eb` | Match | **VERIFIED** |
| `Reviewer3_response.md` | 5,915 | `6127d2ec1df58934963bea40121a01e45e90dea50c7249964a074237442aaa9b` | Match | **VERIFIED** |
| `README_VI.md` | 4,302 | `24c531fb7dfc3dc77ab10d9b40fdcb9cff7fa967ae7dcc53ef0e7ba970a4721d` | Match | **VERIFIED** |
| `EmoViS_LaTeX_source.zip` | 434,436 | `d756b3c5d5630d6767f916ba605c9291c62b4555b61843ab3f30cbe3c5edbba9` | Match | **VERIFIED** |
| `EmoViS_R3_canonical_evidence_20261202.zip` | 106,394 | `17a4335fb794bc6ca2de5d9a2f5ec81cc64e3be1b940dc014a84b17f60cbe28d` | Match | **VERIFIED** |
| `SHA256.json` | 594 | `d3c5ca0278c0...` (self-excluded manifest) | Manifest file | **MISMATCHED** (references missing file below) |
| `BAO_CAO_NGAN.txt` | — | — | `d29ce2b3c43048e27afb8a113f39d0a4d6fbc4d9abcd132d31915636d3fd3315` | **MISSING** |

**Manifest Finding:** `SHA256.json` declares `BAO_CAO_NGAN.txt`, but that file was omitted when `EmoViS_R3_handoff_submit.zip` (and `EmoViS_R3_ban_giao_20261202/`) was packaged. All five expected scientific deliverables listed in `README_VI.md` are present and match their SHA-256 digests.

---

## 2. Nested Archive 1: `EmoViS_LaTeX_source.zip` vs. Original `../AMI2026/`

All `8` files inside `EmoViS_LaTeX_source.zip` (`AMI2026/*`) were compared against the original submitted manuscript directory `c:\Users\Admin\Documents\FUTURE\NLPR\Project\AMI2026\`:

| Archive Path | Size (bytes) | SHA-256 (prefix) | Comparison vs. Original `../AMI2026/` | Purpose | Status |
|---|---:|---|---|---|---|
| `AMI2026/main.tex` | 30,291 | `b8e70e09fd2a` | **MODIFIED** (orig: 38,113 B) | Revised manuscript LaTeX source | **PARTIALLY_VERIFIED** (see Report 04: Table 7 bug) |
| `AMI2026/references.bib` | 7,858 | `db9417ff450b` | **IDENTICAL_RAW** | Bibliography (18 entries) | **VERIFIED** |
| `AMI2026/figures/fig_architecture.pdf` | 506,383 | `e95812f9e571` | **IDENTICAL_RAW** | Architecture figure (Fig. 1) | **PARTIALLY_VERIFIED** (minor text/OOV label drift) |
| `AMI2026/llncs.cls` | 42,249 | `ac191e65422a` | **IDENTICAL_RAW** | Springer LNCS class | **VERIFIED** |
| `AMI2026/splncs04.bst` | 32,146 | `564cb6156e24` | **IDENTICAL_RAW** | Springer LNCS bibliography style | **VERIFIED** |
| `AMI2026/README.md` | 1,605 | `8dbdd0e391b8` | **MODIFIED** (orig: 1,485 B) | Build instructions | **VERIFIED** |
| `AMI2026/revision-checklist.md` | 2,400 | `bd81c252cbb9` | **MODIFIED** (orig: 2,334 B) | Revision completion checklist | **VERIFIED** |
| `AMI2026/ALT_TEXT.md` | 806 | `f09bfaa2d333` | **MODIFIED** (orig: 615 B) | Figure accessibility alt-text | **VERIFIED** |

---

## 3. Nested Archive 2: `EmoViS_R3_canonical_evidence_20261202.zip` vs. Merged Repo (`a56eacb`)

Internal self-integrity check of `package_sha256.json`: **`47/47` files verified (`0` mismatches, `0` missing)**.  
Total entries inside ZIP: `48` (`47` manifest-covered files + `package_sha256.json`).

### 3.1 Complete Inventory & Repo Comparison Table

| Archive Relative Path | Size (B) | SHA-256 (prefix) | Campaign / Experiment | Merged Repo (`a56eacb`) Comparison | Classification |
|---|---:|---|---|---|---|
| `package_sha256.json` | 5,993 | `a6293874bb63` | `R3-FINAL-RECONCILE` | Package-only manifest | **VERIFIED** |
| `README_R3_EVIDENCE.md` | 1,667 | `44e62e3ed7d0` | `R3-FINAL-RECONCILE` | Package-only guide | **VERIFIED** |
| `configs/canonical/f7_r3_matched.yaml` | 1,404 | `82bf0b9c2a25` | `F7` (seeds 42,1,7) | **IDENTICAL_RAW** | **VERIFIED** |
| `configs/canonical/f8_r3_matched.yaml` | 1,420 | `e1f716b060f7` | `F8` (seeds 42,1,7) | **IDENTICAL_RAW** | **VERIFIED** |
| `scripts/r3_evaluate.py` | 26,236 | `dc471c4a96dd` | `F7`/`F8` + 4-cell core | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `scripts/r3_four_cell.py` | 24,199 | `f18100f85e98` | `p02_rerun_20261127` + `F7`/`F8` | **DIFFERS_CONTENT** (repo: 18,743 B, Nov 30) | **MISMATCHED** (repo stale) |
| `scripts/r3_verify_four_cell.py` | 14,411 | `6754a1e7c72e` | `p02_rerun_20261127` + `F7`/`F8` | **DIFFERS_CONTENT** (repo: 8,435 B, Nov 30) | **MISMATCHED** (repo stale) |
| `scripts/r3_verify_p04.py` | 9,709 | `beaed2204a71` | `P04` Unicode subgroups | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/REVIEW_VALIDATION.md` | 2,555 | `c349f8a0d8d0` | CPU test env spec | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/FOUR_CELL.md` | 10,173 | `93c2c8473a0c` | `R3-FINAL-RECONCILE` | **DIFFERS_CONTENT** (repo: 8,926 B, Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/REPORT.md` | 6,615 | `1394d4643eb9` | `F7`/`F8` + Dec 2 summary | **DIFFERS_CONTENT** (repo: 5,060 B, Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/FINAL_HANDOFF_CHECKLIST.md` | 4,224 | `43abbf87a88e` | `R3-FINAL-RECONCILE` | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/REPOSITORY_AUDIT.md` | 18,000 | `53c667ce65c7` | `R3-P0-01` audit | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/loss_semantics_audit.md` | 8,912 | `936c47b50e93` | `R3-P0-01` loss audit | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/manuscript_consistency_audit.md` | 6,337 | `fa7844b0362b` | `R3-P0-05` audit | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/evidence/bootstrap_manifest.json` | 4,357 | `7d915e89a10f` | `F7`/`F8` 2-cell | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/checksums.json` | 756 | `4f99f4d9d4c4` | `F7`/`F8` 2-cell | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/data_manifest.json` | 4,625 | `b8c4a5937ef3` | `ViGoEmotions` v3 | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/ensemble_metrics.json` | 688 | `b8fb5d69c7aa` | `F7`/`F8` 2-cell | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/environment_manifest.json` | 2,614 | `194dd949f8b1` | `F7`/`F8` Kaggle runtime | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/matched_results.csv` | 602 | `d311f739ff8e` | `F7`/`F8` 2-cell | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/paired_tests.csv` | 309 | `b6fe731ac2df` | `F8-F7` 2-cell | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/per_seed_results.csv` | 610 | `e18469915ec6` | `F7`/`F8` seeds 42,1,7 | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/run_provenance.json` | 27,553 | `93d6f8e522c4` | `F7`/`F8` 6 runs | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/four_cell/four_cell_interpretation.md` | 636 | `6839dfa9937d` | 4-cell interpretation | **IDENTICAL_LF_ONLY** | **VERIFIED** |
| `reports/reviewer03/evidence/four_cell/bootstrap_manifest.json` | 8,944 | `fdd0dc6d5d67` | `p02_rerun_20261127` + `F7`/`F8` | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/checksums.json` | 1,251 | `3d72db152a01` | `R3-FINAL-RECONCILE` | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/ensemble_metrics.json` | 1,372 | `818d2783b090` | `p02_rerun_20261127` + `F7`/`F8` | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/evaluator_output_sha256.json` | 4,320 | `78063e2c1cb7` | `R3-FINAL-RECONCILE` | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/input_audit.json` | 22,414 | `949492f67473` | 12-run audit | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/matched_results.csv` | 1,161 | `62a3ce615677` | `p02_rerun_20261127` + `F7`/`F8` | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/output_verification.json` | 2,369 | `2b02dfdd6ca4` | Verifier receipt | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/paired_tests.csv` | 592 | `2868f35d5724` | 4 primary contrasts | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/per_seed_results.csv` | 1,278 | `aa198d3d9342` | 12 seed runs | **DIFFERS_CONTENT** (repo has Nov 30) | **MISMATCHED** (repo stale) |
| `reports/reviewer03/evidence/four_cell/manuscript_metrics.json` | 7,871 | `d8b97cb1dcb4` | Canonical SSOT values | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/evidence/four_cell/p04_verification.json` | 4,355 | `c65f81f37eda` | `P04` subgroup audit | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/evidence/four_cell/reconciliation_commands.json` | 4,666 | `ad74ddaaa009` | CLI execution ledger | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/evidence/four_cell/subgroup_results.csv` | 794 | `fbc1ebeeb395` | 4 exploratory subgroups | **MISSING_IN_REPO** | **MISSING** (in repo) |
| `reports/reviewer03/evidence/four_cell_superseded_20261130/*` (10 files) | 38,099 total | matches repo `four_cell/` LF 10/10 | Mixed Nov 26/27 (superseded) | **MISSING_IN_REPO** (repo keeps them as active `four_cell/`) | **HISTORICAL** |

---

## 4. Missing External Artifacts Required for Full Prediction-Level Replay

The December 2 evidence archive is intentionally lightweight (`106 KB`, metadata/CSV/JSON/scripts only). The following binary/array artifacts are **MISSING** from both `EmoViS_R3_handoff_submit.zip` and the merged repository:

| Missing Artifact Group | Required For | Classification |
|---|---|---|
| `../Reviewer03_C0_C1_seed42_20261127` (`shared_contract.json`, `pair_manifest.json`, `label_order.json`, reference `C0`/`C1` metadata) | `tests/test_r3_staging.py`, `tests/test_r3_training.py`, `r3_evaluate.py`, `r3_four_cell.py` | **MISSING** |
| `../P02_R3_discrepancy_evidence_20261202` (6 canonical `C0`/`C1` `p02_rerun_20261127` prediction bundles + `canonical/evaluation/*_ensemble`) | Independent raw-array replay of `C0`/`C1` ensembles & paired bootstrap | **MISSING** |
| 6 verified `F7`/`F8` run bundles (`R3-F{7,8}-S{42,1,7}-A01`, `.npy` predictions + `.pt` checkpoints) | Independent raw-array replay of `F7`/`F8` ensembles & checkpoint inspection | **MISSING** |
| `../P04_Reviewer03_tables_20261202` + `EmoViS_R3_F7_F8_ensembles_R1_handoff.zip` | Independent execution of `scripts/r3_verify_p04.py` | **MISSING** |
| 6 `C0`/`C1` `.pt` checkpoint binaries + 3 R1 source scripts (`kaggle_runner.py`, `p02_logging.py`, `run_decisive_ablations.py`) | Checkpoint-level and training-wrapper verification of `C0`/`C1` (absent even from R3's workstation per `input_audit.json` lines 504–517) | **UNVERIFIABLE** / **MISSING** |
