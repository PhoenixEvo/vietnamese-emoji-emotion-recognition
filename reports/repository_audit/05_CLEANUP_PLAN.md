# Phase E — Repository Cleanup, Reorganization, and Standardization Plan

**Status:** PENDING RESEARCH-LEAD APPROVAL (No existing files have been moved, renamed, or deleted yet)  
**Audit Date:** 2026-11-22

---

## 1. Objectives of Stage 2 Cleanup & Standardization

1. Separate verified, historical, auxiliary, and quarantined/mismatched artifacts cleanly under `artifacts/` (and standardize confusing file/folder names such as `A0_Baseline_Clean` vs `A0_Baseline-Clean`, `A3_EmoViS_CB` vs `A3_EmoViS+CB`, and `ensemble_emovis` vs `ensemble_emoviscb`).
2. Preserve all scientifically meaningful historical artifacts and all uncommitted user work (`notebooks/C4_Loss_Comparison.ipynb`, `notebooks/C6a_MulSupCon.ipynb`).
3. Keep canonical datasets (`data/vigoemotions/`, `data/emoji2vec.bin`), normalization resources (`docs/`), and active Strategy B files intact so no existing workflow breaks.
4. Provide a unified CLI interface (`scripts/`), lightweight CPU-only automated reproducibility tests (`tests/`), and complete onboarding documentation (`docs/REVIEWER_AGENT_ONBOARDING.md` + `reports/repository_audit/FINAL_REPOSITORY_AUDIT_REPORT.md`) for **Reviewer 01** and **Reviewer 03** agents.

---

## 2. Target Repository Layout

```text
vietnamese-emoji-emotion-recognition/
├── configs/
│   ├── canonical/                 # Clean standardized configs for CLI & Reviewer 01/03 runs
│   └── legacy/                    # Preserved legacy visobert_*.yaml & c3_clean.yaml
├── data/
│   ├── emoji2vec.bin              # Preserved untouched
│   ├── vigoemotions/              # Preserved untouched (16,531 / 2,066 / 2,067)
│   └── vigoemotions_extended/     # Preserved (train.csv, val.csv, test.csv, dataset_V1.xlsx; quarantine duplicate train - extended.csv)
├── docs/                          # Canonical resources (emojis.json, label_dict.json, patterns.json, teencode4.txt) + guides + REVIEWER_AGENT_ONBOARDING.md
├── src/
│   ├── c3_clean/                  # Preserved; add 4A checkpoint compatibility helper if needed
│   ├── emovis/ (or unified helpers) # Shared pure-numpy/python evaluation, validation & artifact utils (no duplicate logic)
│   └── ...                        # Legacy Phase 1/2 modules preserved or clearly documented as legacy
├── scripts/
│   ├── emovis_cli.py              # Unified CLI: validate-data, validate-artifacts, evaluate, ensemble, stats, train
│   ├── run_decisive_ablations.py  # Preserved canonical C0/C1/C2 runner
│   ├── strategy_b_campaign.py     # Preserved canonical Strategy B runner
│   └── ...                        # Existing utility scripts
├── artifacts/
│   ├── verified/                  # Verified 4A seed bundles + verified recomputed 4A 3-seed ensembles (standardized names)
│   ├── historical/                # Preserved Historical C3 Ensemble (0.6329), c1-c4 CSV reports, C3_Backbone, C4_Losses, C6a_MulSupCon, Strategy B prelaunch
│   └── quarantine/                # Mixed c3_clean/predictions/, stale c3_clean audits, mismatched stats, underfit final_evaluation, Gemini 100-row run, duplicate data/docs, scratch debug files
├── reports/
│   ├── repository_audit/          # 01..05, artifact_registry.json, CLEANUP_MANIFEST.md, FINAL_REPOSITORY_AUDIT_REPORT.md
│   ├── reviewer01/                # Ready directory for Reviewer 01 outputs
│   └── reviewer03/                # Ready directory for Reviewer 03 outputs
├── tests/
│   ├── test_strategy_b_notebook.py # Preserved
│   └── test_reproducibility.py    # New CPU-only automated checks
└── notebooks/                     # Preserved (including uncommitted C4_Loss_Comparison.ipynb & C6a_MulSupCon.ipynb)
```

---

## 3. Exact Planned File & Folder Operations (Source -> Destination)

### Category 1: Files & Directories Preserved Unchanged In-Place
- `data/vigoemotions/{train.csv,val.csv,test.csv,README.md}`
- `data/emoji2vec.bin`
- `docs/{emojis.json,label_dict.json,patterns.json,teencode4.txt,C3_KAGGLE_DISTRIBUTED_RUNS.md,C3_KAGGLE_UPLOAD_CHECKLIST.md,STRATEGY_B_NOTEBOOK_HANDOFF.md,STRATEGY_B_PRELAUNCH_20261029.md}`
- `notebooks/C4_Loss_Comparison.ipynb` and `notebooks/C6a_MulSupCon.ipynb` (user's uncommitted modifications)
- `notebooks/EmoViS_Strategy_B_T4x2.ipynb`, `notebooks/EmoViS_Decisive_Ablations_Kaggle.ipynb`, `notebooks/EmoViS_A0..A3.ipynb`, `notebooks/appendix/nb1..nb6.ipynb` (updated/documented if needed only when explicitly approved; `nb1..nb6` can stay untouched or have path notes in onboarding)
- `scripts/strategy_b_campaign.py`, `scripts/build_strategy_b_notebook.py`, `scripts/run_decisive_ablations.py`, `scripts/collect_strategy_b_prelaunch.ps1`
- `tests/test_strategy_b_notebook.py`
- `src/c3_clean/*`, `src/*`, `modal_app.py`, `requirements.txt`, `.gitignore`

### Category 2: Reorganize & Standardize Names — Verified 4A Artifacts (`outputs/` -> `artifacts/verified/`)
Standardizes inconsistent Kaggle artifact naming (`__seed` vs `_seed`, `A0_Baseline` vs `A0_Baseline_Clean`, `A3_CB` vs `A3_EmoViS_CB`) and adds verified `ensemble/` subdirectories:

| Action | Source Path | Destination Path | Size (MB) | Notes |
|---|---|---|---:|---|
| Move & Rename | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed42` | `artifacts/verified/4a_A0_baseline_cls_wbce/seed_42` | 391.02 | Contains `.pt`, `val_probs.npy`, `test_probs.npy`, targets, `thresholds.json`, `metrics.json` |
| Move & Rename | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed1` | `artifacts/verified/4a_A0_baseline_cls_wbce/seed_1` | 391.02 | Same |
| Move & Rename | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed7` | `artifacts/verified/4a_A0_baseline_cls_wbce/seed_7` | 391.02 | Same |
| Move & Rename | `outputs/A1_ASL/artifacts/A1_ASL__seed42` | `artifacts/verified/4a_A1_text_cls_asl/seed_42` | 391.02 | Same |
| Move & Rename | `outputs/A1_ASL/artifacts/A1_ASL__seed1` | `artifacts/verified/4a_A1_text_cls_asl/seed_1` | 391.02 | Same |
| Move & Rename | `outputs/A1_ASL/artifacts/A1_ASL__seed7` | `artifacts/verified/4a_A1_text_cls_asl/seed_7` | 391.02 | Same |
| Move & Rename | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed42` | `artifacts/verified/4a_A2_emovis_mean_asl/seed_42` | 396.67 | Same |
| Move & Rename | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed1` | `artifacts/verified/4a_A2_emovis_mean_asl/seed_1` | 396.67 | Same |
| Move & Rename | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed7` | `artifacts/verified/4a_A2_emovis_mean_asl/seed_7` | 396.67 | Same |
| Move & Rename | `outputs/A2_EmoViS/artifacts/summary_A2_EmoViS.csv` | `artifacts/verified/4a_A2_emovis_mean_asl/summary_seeds.csv` | <0.01 | Preserved |
| Move & Rename | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed42` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_42` | 396.67 | Same |
| Move & Rename | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed1` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_1` | 396.67 | Same |
| Move & Rename | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed7` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_7` | 396.67 | Same |
| Move & Rename | `outputs/A3_CB/artifacts/summary_A3_EmoViS_CB.csv` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/summary_seeds.csv` | <0.01 | Preserved |
| Generate (CLI) | — (computed from verified seed arrays) | `artifacts/verified/4a_{A0..A3}/ensemble/` | ~2.0 MB total | Stores verified averaged `val_probs.npy`, `test_probs.npy`, `thresholds.json`, `metrics_exact.json`, `per_class_metrics.csv` |

### Category 3: Archive Scientifically Meaningful Historical & Auxiliary Results (`outputs/` -> `artifacts/historical/`)

| Action | Source Path | Destination Path | Size (MB) | Notes |
|---|---|---|---:|---|
| Move & Rename | `outputs/c3_clean_ensemble/c3_clean_artifacts` | `artifacts/historical/c3_historical_ensemble_06329` | 10.90 | Preserves headline `0.632941` probability arrays, thresholds, `emoji_analysis/`, `paper/`, logs |
| Move & Rename | `outputs/c3_clean_ensemble/c3_clean_runtime.yaml` | `artifacts/historical/c3_historical_ensemble_06329/c3_clean_runtime.yaml` | <0.01 | Preserved |
| Move & Rename | `outputs/c1-visobert_reproduce` | `artifacts/historical/legacy_reports/c1_visobert_reproduce` | 0.01 | Preserves `baseline_classification_report.csv` (`MF1=0.6141`) |
| Move & Rename | `outputs/c2-visobert_extended` | `artifacts/historical/legacy_reports/c2_visobert_extended` | 0.01 | Preserves `extended_classification_report.csv` |
| Move & Rename | `outputs/c3-asl_emojicb_original` | `artifacts/historical/legacy_reports/c3_asl_emojicb_original` | 0.03 | Preserves 12 legacy C3 report CSVs |
| Move & Rename | `outputs/c4-asl_emojicb_rdrop_extended` | `artifacts/historical/legacy_reports/c4_asl_emojicb_rdrop_extended` | 0.01 | Preserves 6 legacy C4 report CSVs |
| Move & Rename | `outputs/C3_Backbone/C3_Backbone` | `artifacts/historical/auxiliary_single_seed/c3_backbone` | 1.15 | 4 backbone single-seed runs + `C3_summary.csv` |
| Move & Rename | `outputs/C4_Losses/C4_Losses` (excluding `Loss_ASL_Reference__seed42`) | `artifacts/historical/auxiliary_single_seed/c4_losses` | 1.75 | 6 loss single-seed runs + `C4_summary.csv` |
| Move & Rename | `outputs/C6a_MulSupCon/C6a_MulSupCon` | `artifacts/historical/auxiliary_single_seed/c6a_mulsupcon` | 0.25 | `MulSupCon__seed42` |
| Move | `outputs/strategy_b_prelaunch` | `artifacts/historical/strategy_b_prelaunch` | 0.01 | Immutable pre-launch collection evidence |

### Category 4: Quarantine Mismatched, Stale, Duplicate & Obsolete Artifacts (`outputs/` / `data/` / `scratch/` -> `artifacts/quarantine/`)
*No quarantined file is deleted; all items are preserved with full rollback paths in `CLEANUP_MANIFEST.md`.*

| Action | Source Path | Destination Path | Size (MB) | Reason for Quarantine |
|---|---|---|---:|---|
| Move | `outputs/c3_clean` | `artifacts/quarantine/c3_clean_stale_and_mixed` | 6.46 | Contains 25 duplicate `.npy` files (`predictions/`), 3 misnamed ensemble arrays, stale pre-`2ee0104` `data_audit.json`/`final_discrepancy_report.md`, mismatched `taco_cosine_stats.json`, `bootstrap_results.csv`, `paper_numbers_summary.md` |
| Move | `outputs/final_evaluation` | `artifacts/quarantine/final_evaluation_underfit_c3_clean` | 72.78 | Superseded underfit (`lr=2e-5`, `max_len=128`) and collapsed R-Drop runs |
| Move | `outputs/C3_Backbone/Gemini_35_flash_lite` | `artifacts/quarantine/gemini_35_flash_lite_mismatched_100` | 0.03 | Truncated 100-row LLM run whose `test_targets.npy` mismatches canonical test rows |
| Move | `outputs/C4_Losses/C4_Losses/Loss_ASL_Reference__seed42` | `artifacts/quarantine/c4_loss_asl_reference_duplicate` | 0.24 | Byte-identical duplicate of `4A A2_EmoViS seed 42` |
| Move | `outputs/*/__huggingface_repos__.json` and `outputs/*/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/` | ~0.50 | Kaggle execution wrapper metadata/plots detached from cleaned folders |
| Move | `data/docs` | `artifacts/quarantine/duplicate_data_docs` | 0.03 | Exact byte-for-byte duplicate of `docs/` |
| Move | `data/vigoemotions_extended/train - extended.csv` | `artifacts/quarantine/duplicate_extended_train_csv/train - extended.csv` | 2.88 | Exact byte-for-byte duplicate of `data/vigoemotions_extended/train.csv` |
| Move | `scratch/` non-cache debug files (`A0_baseline_extract.py`, `*.txt`) | `artifacts/quarantine/scratch_debug_files/` | 0.46 | Temporary debug artifacts from prior sessions |
| Move | `log.txt`, `output.txt` | `artifacts/quarantine/root_legacy_logs/` | 0.01 | Legacy root log files (`log.txt`, empty `output.txt`) |

### Category 5: Config Organization (`configs/`)
- Keep existing legacy YAML files (`configs/visobert_*.yaml`, `configs/c3_clean.yaml`) in `configs/legacy/` (or keep in `configs/` if `modal_app.py` references them—better: leave existing `configs/*.yaml` in `configs/legacy/` ONLY if we update or keep root compatibility; safest non-breaking option: **keep existing `configs/*.yaml` in `configs/` or add a clean `configs/canonical/` directory** for standardized CLI configs `4a_baseline_wbce.yaml`, `4a_emovis_asl_cb.yaml`, `decisive_c0_wbce.yaml`, `decisive_c1_emoji_wbce.yaml`, `strategy_b_a3.yaml`). Let's create `configs/canonical/` without breaking existing `configs/*.yaml` paths!

### Category 6: Candidates for Eventual Deletion (Not Deleted Automatically in Stage 2)
Only after research-lead confirmation in a future step (or left quarantined safely):
- `artifacts/quarantine/c3_clean_stale_and_mixed/predictions/` (~6.3 MB of redundant `.npy` copies already verified in `artifacts/verified/` and `artifacts/historical/`).
- `artifacts/quarantine/duplicate_data_docs/` (0.03 MB).
- `artifacts/quarantine/duplicate_extended_train_csv/` (2.88 MB).
- `scratch/emovis_uv_cache/` (local uv package cache—check size before any deletion).
- Empty `.agents/` directory and `artifacts/quarantine/root_legacy_logs/output.txt` (0 bytes).

---

## 4. Rollback Strategy

Every move/rename in Stage 2 will be logged line-by-line in `reports/repository_audit/CLEANUP_MANIFEST.md` with exact source path, destination path, timestamp, and SHA256 verification. Because **zero files are permanently deleted**, any operation is 100% reversible by moving each destination path back to its recorded original path (and restoring `outputs/`).

---

## 5. Mandatory Approval Gate

Please review the planned moves, renames, quarantines, and new `configs/canonical/` + `scripts/emovis_cli.py` + `tests/test_reproducibility.py` additions above.

**Questions for explicit confirmation before Stage 2:**
1. Do you approve relocating `outputs/A0_Baseline..A3_CB` -> `artifacts/verified/...`, `outputs/c3_clean_ensemble`, `c1..c4`, `C3_Backbone`, `C4_Losses`, `C6a_MulSupCon`, `strategy_b_prelaunch` -> `artifacts/historical/...`, and the mismatched/stale/duplicate files -> `artifacts/quarantine/...` (and removing empty `outputs/` subdirs once emptied)?
2. Should `configs/*.yaml` stay in `configs/` as-is while adding `configs/canonical/*.yaml` (zero risk to existing scripts), or do you also want legacy configs moved to `configs/legacy/`?
3. Should temporary files in `scratch/` (including `scratch/emovis_uv_cache/`) be quarantined/deleted or left alone?
