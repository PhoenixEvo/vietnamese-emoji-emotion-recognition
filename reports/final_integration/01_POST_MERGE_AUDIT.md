# 01 — Post-Merge Repository Audit

**Audit Date:** 2026-12-06  
**Repository:** `vietnamese-emoji-emotion-recognition` (`origin`: `https://github.com/FlynnBui399/vietnamese-emoji-emotion-recognition.git`)  
**Audited HEAD:** `a56eacb` (`feat(reviewer03): Add the matched F7/F8 pipeline and verified results`, merged `2026-12-02 10:31:53 +0800`)  
**Audit Scope:** Non-destructive post-merge inspection of Git history, branch state, merged Reviewer 03 PR contents, test suite health, code/artifact inventory, and drift relative to the December 2 handoff package (`EmoViS_R3_handoff_submit.zip`).

---

## 1. Repository & Git State

### 1.1 Branch & Commit Timeline

Before inspection, local `main` stood at `8cab79a` (`behind 4` relative to `origin/main`). A clean fast-forward pull (`git pull --ff-only origin main`) updated local `main` to `a56eacb` without touching uncommitted local notebooks.

| Commit | Date | Author | Subject |
|---|---|---|---|
| `a56eacb` (`HEAD -> main`, `origin/main`) | 2026-12-02 10:31:53 +0800 | Nguyễn Nhật Phát | `feat(reviewer03): Add the matched F7/F8 pipeline and verified results` |
| `c1c9e39` (`origin/revision/reviewer03-matched-pipeline`) | 2026-11-30 19:27:14 +0700 | han-labs | `Add matched four-cell Reviewer 3 evaluation` |
| `92bcad6` | 2026-11-30 12:23:34 +0700 | han-labs | `Record verified Reviewer 3 matched results and replay evidence` |
| `de94825` | 2026-11-30 12:21:19 +0700 | han-labs | `Add matched Reviewer 3 training and evaluation pipeline` |
| `8cab79a` (pre-PR base) | 2026-11-22 18:13:29 +0800 | Nguyễn Nhật Phát | `Add Strategy B campaign harness, Kaggle T4x2 notebook, and verification tests` |
| `92d369c` | 2026-11-22 18:13:27 +0800 | Nguyễn Nhật Phát | `Audit, reorganize artifacts, and standardize reproducibility CLI and tests` |

### 1.2 Uncommitted Working-Tree Changes Preserved

Two pre-existing user-modified notebooks remain untouched in the working tree:
- `M notebooks/C4_Loss_Comparison.ipynb`
- `M notebooks/C6a_MulSupCon.ipynb`

No tracked dataset files (`data/vigoemotions/*`, `data/emoji2vec.bin`) or historical artifacts were modified.

### 1.3 Branches

- Local branch: `main` (`a56eacb`)
- Remote branches:
  - `origin/main` (`a56eacb`)
  - `origin/revision/reviewer03-matched-pipeline` (`c1c9e39`)
- No `revision/reviewer01-*` branch exists on `origin` yet.

---

## 2. Merged Reviewer 03 PR Inventory (`8cab79a..a56eacb`)

The merged PR modified **35 files** (`+4,147 / -5` lines):

| Category | Files Added / Modified |
|---|---|
| Canonical configs (`2` added) | `configs/canonical/f7_r3_matched.yaml`, `configs/canonical/f8_r3_matched.yaml` |
| Training & Kaggle scripts (`7` added) | `src/r3_training.py`, `scripts/r3_train.py`, `scripts/build_r3_kaggle.py`, `scripts/r3_kaggle_entry.py`, `scripts/r3_evaluate.py`, `scripts/r3_four_cell.py`, `scripts/r3_verify_four_cell.py` |
| Reviewer 03 reports (`3` added) | `reports/reviewer03/REPORT.md`, `reports/reviewer03/FOUR_CELL.md`, `reports/reviewer03/REVIEW_VALIDATION.md` |
| F7/F8 two-cell evidence (`9` added) | `reports/reviewer03/evidence/{bootstrap_manifest.json,checksums.json,data_manifest.json,ensemble_metrics.json,environment_manifest.json,matched_results.csv,paired_tests.csv,per_seed_results.csv,run_provenance.json}` |
| Four-cell evidence (`10` added) | `reports/reviewer03/evidence/four_cell/{bootstrap_manifest.json,checksums.json,ensemble_metrics.json,evaluator_output_sha256.json,four_cell_interpretation.md,input_audit.json,matched_results.csv,output_verification.json,paired_tests.csv,per_seed_results.csv}` |
| Tests (`2` added, `2` modified) | Added `tests/test_r3_staging.py`, `tests/test_r3_training.py`; updated `tests/test_reproducibility.py` (added `f7_r3_matched.yaml` and `f8_r3_matched.yaml` checks) and `tests/test_strategy_b_notebook.py` (LF-normalized embedded source check on Windows) |

---

## 3. Critical Finding: Merged PR Contains Superseded Nov 30 Results, NOT Dec 2 Reconciliation

**Direct byte-level verification (LF-normalized SHA-256) proves that `a56eacb` does NOT contain the December 2 canonical reconciliation (`R3-FINAL-RECONCILE`).**

1. **Exact Match to Superseded Nov 30 Mixed-Seed Results:** All **10/10 files** in `reports/reviewer03/evidence/four_cell/` on `main` (`a56eacb`) are **LF-byte-identical** to `reports/reviewer03/evidence/four_cell_superseded_20261130/` inside `EmoViS_R3_canonical_evidence_20261202.zip`.
   - On `main` (`a56eacb`), `reports/reviewer03/evidence/four_cell/paired_tests.csv` still reports the superseded mixed-campaign numbers:
     - `C1-C0` `mf1_opt`: `point_delta = -0.003785`, `95% CI = [-0.011272, +0.003533]`, `p_raw = 0.318868`, `p_holm = 0.637736` (using the old Nov 26 seed-42 export mixed with Nov 27 seeds 1 and 7).
     - `C1-C0` `map`: `point_delta = +0.003787`, `p_raw = 0.140386`, `p_holm = 0.421158`.
     - `F8-F7` `mf1_opt`: `p_holm = 0.637736` (stale Holm adjustment driven by the stale C1-C0 raw p-values).
   - In contrast, the December 2 canonical reconciliation reports `C1-C0` `mf1_opt = -0.001633` (`p_holm = 1.000000`), `C1-C0` `map = +0.003617` (`p_holm = 0.467953`), `F8-F7` `mf1_opt = +0.002279` (`p_holm = 1.000000`), and `F8-F7` `map = -0.005871` (`p_holm = 0.211179`).
2. **Missing December 2 Files in Merged `main` (`19` files absent from repo):**
   - `scripts/r3_verify_p04.py`
   - `reports/reviewer03/FINAL_HANDOFF_CHECKLIST.md`
   - `reports/reviewer03/REPOSITORY_AUDIT.md`
   - `reports/reviewer03/loss_semantics_audit.md`
   - `reports/reviewer03/manuscript_consistency_audit.md`
   - `reports/reviewer03/evidence/four_cell/manuscript_metrics.json`
   - `reports/reviewer03/evidence/four_cell/p04_verification.json`
   - `reports/reviewer03/evidence/four_cell/reconciliation_commands.json`
   - `reports/reviewer03/evidence/four_cell/subgroup_results.csv`
   - `reports/reviewer03/evidence/four_cell_superseded_20261130/*` (`10` provenance files)
3. **Stale / Outdated Scripts & Reports in Merged `main` (`13` files differ in content from Dec 2 handoff):**
   - `scripts/r3_four_cell.py` (`18,743` bytes in repo vs `24,199` bytes in Dec 2 handoff)
   - `scripts/r3_verify_four_cell.py` (`8,435` bytes in repo vs `14,411` bytes in Dec 2 handoff)
   - `reports/reviewer03/FOUR_CELL.md` (`8,926` vs `10,173` bytes) and `reports/reviewer03/REPORT.md` (`5,060` vs `6,615` bytes)
   - `9` files inside `reports/reviewer03/evidence/four_cell/` (`bootstrap_manifest.json`, `checksums.json`, `ensemble_metrics.json`, `evaluator_output_sha256.json`, `input_audit.json`, `matched_results.csv`, `output_verification.json`, `paired_tests.csv`, `per_seed_results.csv`).
4. **Root Cause Confirmed:** `README_VI.md` (line 24) and `FINAL_HANDOFF_CHECKLIST.md` (line 4) explicitly state that the December 2 reconciliation was kept locally on top of `c1c9e39` pending lead review; merging PR #1 (`c1c9e39` -> `a56eacb`) on December 2 therefore merged only the November 30 snapshot.

---

## 4. Code & Artifact Inventory and Provenance Checks

### 4.1 Code Hash Verification Against `run_provenance.json`

Checking LF-normalized SHA-256 of the F7/F8 training files in `a56eacb` against `reports/reviewer03/evidence/run_provenance.json`:

| File | Matches `run_provenance.json` | Finding |
|---|---|---|
| `configs/canonical/f7_r3_matched.yaml` | Exact LF match | `f5e6be30a40a73c688ea3241d23e7fad633b1ff8f73bbd1fb75fe8490807d30c` |
| `configs/canonical/f8_r3_matched.yaml` | Exact LF match | `ab357d7ad80d0f8f99e0105b0bc8e98cb9dcf70502e2191f3840c2d17d9d56ae` |
| `src/c3_clean/losses.py` | Exact LF match | `cbbb4545fcd72261c45fe9640551c20ea143f9af565f1a1cd2f077358b5cf91d` |
| `scripts/run_decisive_ablations.py` | Exact LF match | `02dc2726e7287eccbd5cc1cfe9f4c4133f4f8abc94067bc88bd4b69049b94f70` |
| `scripts/r3_kaggle_entry.py` | Exact LF match | `6e814de8d48f0645770cb388dcbb1ea53201b464ef31b98f366b035518f0daee` |
| `src/r3_training.py` | Exact match with `+ "\n"` | Differs by 1 stripped trailing blank line (`6dbcf6bc...` -> `1c57f04f...`); zero functional drift (independently verified). |
| `scripts/r3_train.py` | Exact match with `+ "\n"` | Differs by 1 stripped trailing blank line (`5333a510...` -> `52c18e96...`); zero functional drift (independently verified). |

### 4.2 Prediction & Checkpoint Availability in Merged Repository

- **Present locally (`artifacts/verified/` and `artifacts/historical/`):** Historical 4A series (`4a_A0`..`4a_A3` with `.pt` checkpoints + `.npy` arrays), Historical C3 (`c3_historical_ensemble_06329` `.npy` arrays, no `.pt`), legacy reports, and single-seed auxiliary runs (`c3_backbone`, `c4_losses`, `c6a_mulsupcon`).
- **Absent from repository AND local disk:**
  - All 6 canonical `C0`/`C1` prediction bundles (`p02_rerun_20261127`) and their `.pt` checkpoints.
  - All 6 canonical `F7`/`F8` prediction bundles (`R3-F{7,8}-S{42,1,7}-A01`) and their `.pt` checkpoints.
  - External Reviewer 1 / Reviewer 3 exchange packets (`../Reviewer03_C0_C1_seed42_20261127`, `../P02_R3_discrepancy_evidence_20261202`, `../P04_Reviewer03_tables_20261202`).
  - `reports/reviewer01/` contains only `.gitkeep`.
  - Official manuscript / LaTeX files reside outside the repository in `../AMI2026/` (original submission) and in `EmoViS_R3_handoff_submit.zip` (R3 revised draft); no `manuscript/` or `paper/` directory is tracked inside the Git repository.

---

## 5. Post-Merge Test Suite Regression

Executing `python -m unittest discover -s tests -p "test_*.py" -v` on merged `main` (`a56eacb`):

1. **Default environment (without `USE_TF=0`):**
   - `Ran 22 tests in 14.513s` — **`FAILED (failures=1, errors=1)`**
   - `test_r3_training` failed during import because top-level `from transformers import BertConfig, BertModel, BertTokenizer` triggered a broken local `tensorflow`/`ml_dtypes` chain (`AttributeError: module 'ml_dtypes' has no attribute 'float8_e4m3b11'`).
   - `test_r3_staging.StagingTests.test_both_rows_package_and_verify_offline_and_reject_wrong_receipts` failed with `FileNotFoundError: ...\Reviewer03_C0_C1_seed42_20261127\shared_contract.json`.
2. **With TensorFlow disabled (`USE_TF=0`, `TRANSFORMERS_NO_TF=1`, `CUDA_VISIBLE_DEVICES=""`):**
   - `Ran 28 tests in 11.832s` — **`FAILED (failures=1, errors=2)`** (`25/28` passed).
   - Passing: `10/10` in `test_reproducibility.py`, `9/9` in `test_strategy_b_notebook.py`, `1/2` in `test_r3_staging.py`, `5/7` in `test_r3_training.py`.
   - Failing (`3` tests, all due to hardcoded missing external fixture `../Reviewer03_C0_C1_seed42_20261127/shared_contract.json`):
     - `test_r3_staging.StagingTests.test_both_rows_package_and_verify_offline_and_reject_wrong_receipts` (`FAIL`)
     - `test_r3_training.PipelineTests.test_cpu_train_export_validate_and_evaluate_both_cells_and_all_seeds` (`ERROR`)
     - `test_r3_training.RecipeTests.test_strict_profile_and_r1_config_parity` (`ERROR`)

---

## 6. Identified Post-Merge Risks

| Risk ID | Severity | Summary |
|---|---|---|
| `PM-01` | **BLOCKING** | Merged `main` (`a56eacb`) exposes **superseded Nov 30 mixed-seed `four_cell` numbers** (`C1-C0 = -0.003785`) that contradict the Dec 2 manuscript and evidence package (`C1-C0 = -0.001633`). |
| `PM-02` | **BLOCKING** | `tests/test_r3_staging.py` and `tests/test_r3_training.py` break `unittest discover` on any clean checkout lacking the untracked external sibling directory `../Reviewer03_C0_C1_seed42_20261127/`. |
| `PM-03` | **BLOCKING** | None of the 12 canonical `C0`/`C1`/`F7`/`F8` lightweight `.npy` probability/target/ID bundles are present in the repo or handoff ZIP, preventing independent prediction-level replay on the lead's machine. |
| `PM-04` | **MODERATE** | Parallel CLI entry points now exist (`scripts/emovis_cli.py`, `scripts/r3_evaluate.py`, `scripts/r3_four_cell.py`, `scripts/strategy_b_campaign.py`) without a single documented dispatch path or unified manifest schema. |
| `PM-05` | **LOW** | Windows CRLF checkouts produce raw SHA-256 differences against LF-generated `checksums.json` unless LF normalization is applied (already handled in `test_strategy_b_notebook.py`, needs consistent policy across R3 evidence verifiers). |
