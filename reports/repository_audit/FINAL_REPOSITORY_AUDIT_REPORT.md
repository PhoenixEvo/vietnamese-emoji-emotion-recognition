# EmoViS Final Repository Audit & Reproducibility Standardization Report

**Audit Completion Date:** 2026-11-22  
**Baseline Git Commit:** `d27ba33` (`main`)  
**Audience:** Research Lead, Reviewer 01 Coding Agent, Reviewer 03 Coding Agent  
**Non-Destructive Status:** Zero experimental artifacts deleted (`52` cleanup/reorganization operations logged in `reports/repository_audit/CLEANUP_MANIFEST.md`).

---

## A. Executive Summary

The **EmoViS** repository (`28`-label Vietnamese multi-label emotion recognition on `ViGoEmotions`) previously mixed multiple experimental lineages across `outputs/`, `src/`, `scripts/`, and `notebooks/`:

1. **Historical C3 lineage** (`MF1-opt = 0.632941`, `mAP = 0.687815`, now at `artifacts/historical/c3_historical_ensemble_06329/`).
2. **4A notebook lineage** (`4a_A0_baseline_cls_wbce` through `4a_A3_emovis_mean_asl_cb`, reaching `MF1-opt = 0.636837`, `mAP = 0.687507`, now at `artifacts/verified/`).
3. **Controlled `C0`/`C1`/`C2` and Strategy B Kaggle scripts** (`scripts/run_decisive_ablations.py`, `scripts/strategy_b_campaign.py`, `notebooks/EmoViS_Strategy_B_T4x2.ipynb`, whose remote probability bundles reside on Kaggle `nhatphatnguyen/emovis-decisive`).
4. **Conflicting, duplicate, underfit, or mismatched outputs** (`outputs/c3_clean` containing `25` flat byte-duplicate arrays, `3` misnamed ensembles, and pre-`2ee0104` audits; `outputs/final_evaluation` underfit `lr=2e-5` / collapsed R-Drop runs; `Gemini_35_flash_lite` mismatched `100`-row LLM slice; `Loss_ASL_Reference__seed42` duplicate of `4a_A2` seed `42`).

This audit and Stage 2 standardization established:
- Complete provenance cataloging (`reports/repository_audit/artifact_registry.json`, `1,010` indexed pre-ensemble artifacts with SHA-256 digests and status tags).
- Non-destructive directory reorganization into `artifacts/verified/`, `artifacts/historical/`, and `artifacts/quarantine/`, plus dedicated `reports/reviewer01/` and `reports/reviewer03/` output roots.
- Standardized canonical YAML configurations (`configs/canonical/`), a unified CPU-safe/lazy-ML CLI (`scripts/emovis_cli.py`), an onboarding guide (`docs/REVIEWER_AGENT_ONBOARDING.md`), and a `19`-test automated `unittest` suite (`tests/test_reproducibility.py` + `tests/test_strategy_b_notebook.py`) that passes in `10.163s`.

---

## B. Canonical Codebase Map

| Component | Path(s) | Status & Role | Key Provenance / Implementation Notes |
|---|---|---|---|
| **Unified Audit & Experiment CLI** | `scripts/emovis_cli.py` | **Canonical Entrypoint** | Implements `validate-data`, `validate-artifacts`, `compute-metrics`, `build-ensemble`, `paired-stats`, `evaluate-checkpoint` (`predict`), and `train` with non-destructive `--overwrite` protection, pure-Python `.pt` inspection, and `cli_run_record.json` provenance tracking. |
| **Canonical YAML Configurations** | `configs/canonical/*.yaml` | **Canonical Configs** | `c0_text_wbce.yaml`, `c1_emoji2vec_wbce.yaml`, `c2_raw_unicode_wbce.yaml`, `b_a3_emovis_asl_cb.yaml`, `4a_a3_emovis_asl_cb_historical.yaml`. |
| **Controlled `C0`–`C2` Pipeline** | `scripts/run_decisive_ablations.py`, `notebooks/EmoViS_Decisive_Ablations_Kaggle.ipynb` | **Frozen Reference** | Uses `MaskedMeanPooling`, `Linear(300,768)->GELU->LayerNorm`, `char in EMOJI_DATA` extraction, `Weighted BCE`, and `val_macro_f1_fixed_0_5` checkpoint selection. |
| **Strategy B Campaign (`B-C0`, `B-C1`, `B-A3`)** | `scripts/strategy_b_campaign.py`, `notebooks/EmoViS_Strategy_B_T4x2.ipynb`, `tests/test_strategy_b_notebook.py` | **Frozen Active Strategy B** | Controlled T4 x2 notebook + campaign harness adding `B-A3` (`ASL + CB` with `beta=0.999`, `unit_mean_positive_term`) matched against `B-C0`/`B-C1`. Must remain synchronized (`test_embedded_bundle_hashes_match_actual_sources`). |
| **Legacy `c3_clean` Package** | `src/c3_clean/{data_audit,evaluation,losses,model,preprocessing,run_experiments,statistics,training}.py`, `configs/c3_clean.yaml` | **Historical Package** | Uses `emoji_list` + strip variation selectors (`VS`) and `Linear->GELU->LayerNorm`. Useful as reference code for loss/metric definitions, though local `outputs/final_evaluation` runs were underfit (`lr=2e-5`). |
| **Initial Modal `src/` Package** | `src/{config,data,losses,metrics,model,model_emoji,preprocess,train,utils}.py`, `configs/visobert_*.yaml` | **Superseded / Legacy** | Early Modal codebase (`cls` / `attention` / `emoji_proj` variants). Superseded by `c3_clean`, `4A`, and Strategy B. |
| **Canonical Dataset & Emoji Resources** | `data/vigoemotions/{train,val,test}.csv`, `data/emoji2vec.bin`, `docs/{label_dict.json,pattern.txt,teencode.txt,emojicon.txt}` | **Immutable Ground Truth** | Verified LF SHA-256 digests, `16,531` train / `2,066` val / `2,067` test rows, `0` ID overlap, `0` multi-label duplicates per comment, `emoji2vec.bin` (`1,661 x 300`). |
| **Preserved Uncommitted Notebooks** | `notebooks/C4_Loss_Comparison.ipynb`, `notebooks/C6a_MulSupCon.ipynb` | **User WIP (Untouched)** | Preserved exactly as left in working tree per audit safety policy. |

---

## C. Verified Experiment Table

### C.1 Verified Local 4A Multi-Seed Series (`artifacts/verified/`)

All `12` seed bundles contain `.pt` checkpoints, `val_probs.npy`, `val_targets.npy`, `test_probs.npy`, `test_targets.npy`, `val_ids.json`, `test_ids.json`, `thresholds.json`, `metrics.json`, `training_history.csv`, and `classification_report.csv`. Ensembles (`ensemble/`) were generated and verified in Stage 2 via `scripts/emovis_cli.py build-ensemble`.

| Verified Directory | Architecture & Projection Order | Seed `42` Test MF1 (`summary_seeds.csv`) | Seed `1` Test MF1 (`summary_seeds.csv`) | Seed `7` Test MF1 (`summary_seeds.csv`) | Ensemble Test MF1 (Val-Tuned) | Ensemble Test MF1 (`0.5`) | Ensemble Test Micro-F1 (Tuned) | Ensemble Test mAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `artifacts/verified/4a_A0_baseline_cls_wbce` | `TextViSoBERT` (CLS, WBCE, `none`) | `0.613445` | `0.621527` | `0.613755` | `0.628027` | `0.624193` | `0.642460` | `0.670846` |
| `artifacts/verified/4a_A1_text_cls_asl` | `TextViSoBERT` (CLS, ASL, `none`) | `0.607001` | `0.612804` | `0.614741` | `0.628802` | `0.599476` | `0.643982` | `0.681764` |
| `artifacts/verified/4a_A2_emovis_mean_asl` | `CleanEmojiViSoBERT (4A)` (`Linear->LN->GELU`, ASL) | `0.616455` | `0.612620` | `0.612234` | `0.635711` | `0.608981` | `0.652280` | `0.687371` |
| `artifacts/verified/4a_A3_emovis_mean_asl_cb` | `CleanEmojiViSoBERT (4A)` (`Linear->LN->GELU`, ASL+CB) | `0.619027` | `0.618778` | `0.622439` | `0.636837` | `0.610466` | `0.651855` | `0.687507` |

### C.2 Historical & Remote Experiments (Non-Directly-Comparable Without Lineage Control)

| Experiment / Directory | Provenance Status | Ensemble Test MF1 (Val-Tuned) | Ensemble Test MF1 (`0.5`) | Ensemble Test Micro-F1 (Tuned) | Ensemble Test mAP | Notes |
|---|---|---:|---:|---:|---:|---|
| `artifacts/historical/c3_historical_ensemble_06329/` | `PARTIALLY_VERIFIED` | `0.632941` | `0.630884` | `0.648576` | `0.687815` | Contains `seed42`, `seed1`, `seed7`, `ensemble/` probability arrays aligned with `val.csv`/`test.csv`, plus `c3_clean_runtime.yaml`; lacks local `.pt` weights. |
| `artifacts/historical/auxiliary_single_seed/` (`c3_backbone`, `c4_losses`, `c6a_mulsupcon`) | `PARTIALLY_VERIFIED` | - | - | - | - | Single-seed auxiliary runs (`seed42` only); preserved for reference, not ensemble claims. |
| `artifacts/historical/legacy_reports/` (`c1`–`c4`) | `OBSOLETE` (History Preserved) | - | - | - | - | Git-tracked legacy classification CSV reports moved via `git mv`. |
| Controlled `C0`, `C1`, `C2` (`0.6297`, `0.6298`, `0.6274`) | External / Kaggle | `0.6297` / `0.6298` / `0.6274` (Manuscript) | - | - | - | Stored on Kaggle dataset `nhatphatnguyen/emovis-decisive` (`5.86 GB`); not present locally. |

---

## D. Mismatched, Unverifiable, and Quarantined Artifacts

Of the `1,010` pre-ensemble artifacts cataloged in `reports/repository_audit/artifact_registry.json`, provenance counts are:
- `OBSOLETE`: `699`
- `PARTIALLY_VERIFIED`: `153`
- `VERIFIED`: `122`
- `DUPLICATE`: `26`
- `MISMATCHED`: `10`

All problematic, duplicate, stale, or mismatched files were isolated under `artifacts/quarantine/` (with zero permanent deletions):

1. `artifacts/quarantine/c3_clean_stale_and_mixed/` (from `outputs/c3_clean/`, also untracked via `git rm --cached`): contained `25` flat byte-identical probability copies, `3` misnamed ensembles, pre-`2ee0104` dataset audits showing test duplicates that no longer exist in canonical `test.csv`, and inconsistent bootstrap/TACO CSVs.
2. `artifacts/quarantine/final_evaluation_underfit_c3_clean/` (from `outputs/final_evaluation/`): underfit runs (`lr=2e-5`, `max_len=128`) and collapsed R-Drop experiments.
3. `artifacts/quarantine/gemini_35_flash_lite_mismatched_100/` (from `outputs/C3_Backbone/Gemini_35_flash_lite/`): rate-limited `100`-row slice whose saved targets did not match canonical first `100` `test.csv` rows.
4. `artifacts/quarantine/c4_loss_asl_reference_duplicate/` (from `outputs/C4_Losses/C4_Losses/Loss_ASL_Reference__seed42/`): byte-identical duplicate of `4a_A2_emovis_mean_asl/seed_42/test_probs.npy`.
5. `artifacts/quarantine/duplicate_data_docs/` (`data/docs/`) and `artifacts/quarantine/duplicate_extended_train_csv/train - extended.csv`: byte-identical duplicates of `docs/` and `data/vigoemotions_extended/train.csv`.
6. `artifacts/quarantine/kaggle_notebook_render_artifacts/`, `artifacts/quarantine/scratch_debug_files/`, and `artifacts/quarantine/root_legacy_logs/` (`log.txt`, `output.txt`): non-scientific wrapper metadata and legacy scratch/log files.

---

## E. Metric Reproduction Summary

All local probability bundles in `artifacts/verified/` and `artifacts/historical/c3_historical_ensemble_06329/` were independently reproduced using pure NumPy/Python evaluation (`scripts/emovis_cli.py compute-metrics`, `build-ensemble`, `validate-artifacts`, and `paired-stats`) cleanly separated from `test.csv`:

1. **Historical C3 Ensemble (`0.6329` manuscript number):**
   - Refitting thresholds strictly on `val_probs.npy` (`grid = 0.05..0.94`, `clip = [0.15, 0.85]`, `min_positives = 10`) matched `thresholds.json` with `max |diff| = 0.00e+00`.
   - Exact test metrics: `MF1-opt = 0.632941`, `MF1-0.5 = 0.630884`, `Micro-F1 = 0.648576`, `mAP = 0.687815` (`hamming_loss = 0.049675`).
2. **Explanation of `0.6329` vs `0.6875` Manuscript Pairing:**
   - The Historical C3 ensemble yields `MF1-opt = 0.632941` (`0.6329`) and `mAP = 0.687815` (`0.6878`), whereas the Verified 4A `A3_EmoViS_CB` ensemble yields `MF1-opt = 0.636837` and `mAP = 0.687507` (`0.6875`). The manuscript paired `0.6329` (Historical C3) with `0.6875` (derived in `notebooks/appendix/nb1_extended_metrics.ipynb` from `4A A3` probability arrays).
3. **4A `A0_Baseline_Clean` Stale Summary Table Note:**
   - Single-seed `metrics.json` and CLI reproduction align with `summary_seeds.csv` (`0.613445`, `0.621527`, `0.613755`) and `test_probs.npy`; stale `multi_seed_results.csv` previously reported slightly different tuned seed values (`0.613272 / 0.623089 / 0.615477`) while matching `MF1-0.5`.
4. **Verified Paired Statistical Runs (`10,000` bootstrap iterations, seed `42`):**
   - `4a_A0` vs `4a_A3`: Full test `delta = +0.008810`, `95% CI = [-0.000361, +0.017936]`, `p_centered = 0.06079` (`emoji_present` `n=536`: `delta = +0.008623`, `p_centered = 0.4251`; `emoji_absent` `n=1,531`: `delta = +0.009380`, `p_centered = 0.0868`).
   - `4a_A0` vs `Historical C3`: Full test `delta = +0.004915`, `95% CI = [-0.003790, +0.013753]`, `p_centered = 0.2716` (`emoji_present` `n=536`: `4a_A0 = 0.615512` vs `hist_c3 = 0.603210`, `delta = -0.012302`; `emoji_absent` `n=1,531`: `delta = +0.007460`).

---

## F. Cleanup Operations Performed

- **Total Logged Operations:** `52` operations recorded in `reports/repository_audit/CLEANUP_MANIFEST.md`.
- **Standardized `artifacts/` Hierarchy:** Replaced ad-hoc `outputs/` folders with `artifacts/{verified,historical,quarantine}` and added `outputs/README.md` explaining the new layout.
- **Git Preservation:** Updated `.gitignore` to ignore large binary `artifacts/*` while preserving tracked `artifacts/historical/legacy_reports/` via `git mv`; removed stale tracked binaries under `outputs/c3_clean/` from the index via `git rm --cached` while moving physical copies safely into `artifacts/quarantine/c3_clean_stale_and_mixed/`.
- **ID Backfilling:** Verified target equality against `val.csv`/`test.csv` and wrote canonical `val_ids.json` and `test_ids.json` across all `12` verified 4A seed directories and all `4` ensembles.
- **Registry Synchronization:** Updated `reports/repository_audit/artifact_registry.json` with both `original_relative_path` and `current_relative_path`; verified `0` missing files across all `1,010` entries.

---

## G. Unified CLI Usage Guide (`scripts/emovis_cli.py`)

Verified subcommands (full logs preserved in `reports/repository_audit/cli_verification_logs/`):

| Subcommand | Purpose | Verification Status & Observed Output |
|---|---|---|
| `validate-data` | Verifies LF CSV hashes, row/positive counts, ID disjointness, `docs/label_dict.json`, and `emoji2vec.bin` coverage under `emoji_list_strip_vs`, `emoji_list_exact`, `char_emoji_data` | **PASSED** (`cross_split_overlap: 0`, `emoji2vec_vocab_size: 1661`, `emoji2vec_dim: 300`) |
| `validate-artifacts` | Verifies array shapes, probability bounds, exact `val`/`test` target & ID ordering, `val`-refit threshold agreement, and `.pt` header consistency | **PASSED** on `4a_A3/seed_42` and `c3_historical_ensemble_06329/ensemble` (`th_diff=0.00e+00`) |
| `compute-metrics` | Fits validation-only thresholds (`source_split="validation"` enforced) and writes `metrics_exact.json`, `thresholds.json`, per-class CSV, and subgroup breakdown | **PASSED** on `c3_historical_ensemble_06329/ensemble` (`MF1-opt=0.632941`, `mAP=0.687815`) |
| `build-ensemble` | Checks target, ID, and checkpoint architecture signatures across seeds (`>= 2`), averages probabilities, computes exact metrics, and refuses mixed-architecture seeds | **PASSED** across all 4 verified 4A experiments (`4a_A0`..`4a_A3`) |
| `paired-stats` | Runs `10,000`-iteration comment-level paired bootstrap + Holm-Bonferroni correction across full test and emoji subgroups plus per-class exact McNemar CSV | **PASSED** on `4a_A0` vs `4a_A3` and `4a_A0` vs `Historical C3` |
| `evaluate-checkpoint` (`predict`) | Inspects `.pt` archive headers/projection order (`--dry-run` on CPU) or runs full checkpoint inference (lazy `torch`/`transformers` import) | **PASSED** (`--dry-run`) on `4a_A3/seed_42` (`linear_layernorm_gelu`) and `4a_A0/seed_42` (`none`) |
| `train` | Validates YAML config, freezes dataset hashes into `frozen_config.json` (`--dry-run`), or dispatches single-seed WBCE training to `run_decisive_ablations.py` | **PASSED** (`--dry-run`) on `configs/canonical/c1_emoji2vec_wbce.yaml` (`seed=42`) |

---

## H. Automated Test Results

**Command Executed (after all final edits):**
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
**Recorded Result (`reports/repository_audit/cli_verification_logs/unittest_results.log`):**
- **Total Tests Executed:** `19` (`10` in `tests/test_reproducibility.py` + `9` in `tests/test_strategy_b_notebook.py`)
- **Result:** `Ran 19 tests in 10.163s` — **`OK`** (`0` failures, `0` errors, `0` skipped)
- **Verified Assertions Include:** LF dataset SHA-256 checksums, zero duplicate labels / cross-split overlap, `28`-label vocabulary identity, `emoji2vec.bin` header (`1,661 x 300`), alignment of all `16` verified 4A folders + `4` Historical C3 folders, validation-only threshold enforcement + zero-diff refit, `.pt` architecture & projection-order inspection, exact metrics (`0.632941`, `0.628027`, `0.628802`, `0.635711`, `0.636837`), bootstrap/Holm-Bonferroni/McNemar invariants, CLI non-destructive overwrite & mixed-architecture guards, all `1,010` registry paths present on disk, and Strategy B embedded notebook SHA-256 integrity.

---

## I. Reviewer 01 Readiness Checklist

- [x] Verified `4a_A0` (WBCE), `4a_A1` (ASL), `4a_A2` (ASL+Emoji2Vec), `4a_A3` (ASL+CB+Emoji2Vec) single-seed and 3-seed ensemble artifacts ready in `artifacts/verified/`.
- [x] Historical C3 (`0.632941`) and auxiliary `c4_losses` single-seed predictions cleanly separated in `artifacts/historical/`.
- [x] Duplicate `Loss_ASL_Reference__seed42` and underfit `final_evaluation` runs quarantined so they cannot distort loss comparisons.
- [x] Paired bootstrap (`10,000` draws) and Holm-Bonferroni per-class McNemar pipeline verified via `scripts/emovis_cli.py paired-stats`.
- [x] Dedicated output folder `reports/reviewer01/` and onboarding playbook (`docs/REVIEWER_AGENT_ONBOARDING.md`) ready.

---

## J. Reviewer 03 Readiness Checklist

- [x] `validate-data` explicitly quantifies `emoji==2.15.0` coverage divergence (`emoji_list_strip_vs` `25.93%` / `80.43%` test OOV-free vs `char_emoji_data` `25.59%` / `72.92%`).
- [x] Projection-layer architectural distinction (`Linear->LayerNorm->GELU` in `4A` verified checkpoints vs `Linear->GELU->LayerNorm` in `src/c3_clean/model.py`, `run_decisive_ablations.py`, and `strategy_b_campaign.py`) automatically detected by `inspect_checkpoint` and enforced by `build-ensemble`.
- [x] Canonical YAML specs (`c0_text_wbce.yaml`, `c1_emoji2vec_wbce.yaml`, `c2_raw_unicode_wbce.yaml`, `b_a3_emovis_asl_cb.yaml`) ready for controlled Strategy B / decisive ablation comparisons.
- [x] Strategy B notebook (`notebooks/EmoViS_Strategy_B_T4x2.ipynb`) and `tests/test_strategy_b_notebook.py` (`9/9` tests OK) verified untouched and synchronized.
- [x] Dedicated output folder `reports/reviewer03/` and onboarding playbook (`docs/REVIEWER_AGENT_ONBOARDING.md`) ready.

---

## K. Remaining Risks and Recommendations

1. **Controlled `C0`/`C1`/`C2` Artifacts Are Remote (Kaggle):** Local copies of `C0` (`0.6297`), `C1` (`0.6298`), and `C2` (`0.6274`) outputs do not exist locally (hosted on `nhatphatnguyen/emovis-decisive`, `5.86 GB`). Any Reviewer 01/03 statistical comparison involving `C0`–`C2` or `B-A3` requires downloading those probability bundles into a controlled subfolder or running Strategy B (`notebooks/EmoViS_Strategy_B_T4x2.ipynb`) on Kaggle T4 x2.
2. **No Local CUDA Training Executed During Audit:** Live ViSoBERT training and checkpoint inference (`torch`/`transformers`) are intentionally kept lazy in `scripts/emovis_cli.py` and should run on Kaggle GPU or Linux CUDA nodes rather than Windows CPU workstations.
3. **Strategy B Live `asl_cb` Training Dispatch:** Calling `emovis_cli.py train --config configs/canonical/b_a3_emovis_asl_cb.yaml` without `--dry-run` explicitly raises `NotImplementedError` directing execution to `scripts/strategy_b_campaign.py` or `notebooks/EmoViS_Strategy_B_T4x2.ipynb` so Strategy B budget/prelaunch gates are not bypassed.
4. **Missing `.pt` Weights in Historical C3:** `artifacts/historical/c3_historical_ensemble_06329/` provides verified prediction/target arrays (`0.632941`), not model weight `.pt` files; therefore it can be used for probability/metric/statistical auditing, not weight-level re-inference.
5. **Working Tree State Before Reviewer Execution:** User changes in `notebooks/C4_Loss_Comparison.ipynb` and `notebooks/C6a_MulSupCon.ipynb` remain preserved untouched alongside the newly staged/organized `artifacts/`, `configs/canonical/`, `scripts/emovis_cli.py`, `tests/test_reproducibility.py`, `docs/REVIEWER_AGENT_ONBOARDING.md`, and `reports/repository_audit/` deliverables. Commit or tag the stabilized audit baseline once reviewed.
