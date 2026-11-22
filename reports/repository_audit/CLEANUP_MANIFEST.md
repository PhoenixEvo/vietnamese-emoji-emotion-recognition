# Repository Cleanup & Reorganization Manifest

**Executed Date:** 2026-11-22  
**Non-Destructive Guarantee:** Zero experimental artifacts were permanently deleted. All deprecated, duplicate, stale, or mismatched files were moved to `artifacts/quarantine/`.

## Executed Operations

| # | Action | Category | Source Path | Destination Path | Rationale |
|---:|---|---|---|---|---|
| 1 | `move` | verified | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed42` | `artifacts/verified/4a_A0_baseline_cls_wbce/seed_42` | Relocated and standardized 4A verified artifact |
| 2 | `move` | verified | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed1` | `artifacts/verified/4a_A0_baseline_cls_wbce/seed_1` | Relocated and standardized 4A verified artifact |
| 3 | `move` | verified | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed7` | `artifacts/verified/4a_A0_baseline_cls_wbce/seed_7` | Relocated and standardized 4A verified artifact |
| 4 | `move` | verified | `outputs/A1_ASL/artifacts/A1_ASL__seed42` | `artifacts/verified/4a_A1_text_cls_asl/seed_42` | Relocated and standardized 4A verified artifact |
| 5 | `move` | verified | `outputs/A1_ASL/artifacts/A1_ASL__seed1` | `artifacts/verified/4a_A1_text_cls_asl/seed_1` | Relocated and standardized 4A verified artifact |
| 6 | `move` | verified | `outputs/A1_ASL/artifacts/A1_ASL__seed7` | `artifacts/verified/4a_A1_text_cls_asl/seed_7` | Relocated and standardized 4A verified artifact |
| 7 | `move` | verified | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed42` | `artifacts/verified/4a_A2_emovis_mean_asl/seed_42` | Relocated and standardized 4A verified artifact |
| 8 | `move` | verified | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed1` | `artifacts/verified/4a_A2_emovis_mean_asl/seed_1` | Relocated and standardized 4A verified artifact |
| 9 | `move` | verified | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed7` | `artifacts/verified/4a_A2_emovis_mean_asl/seed_7` | Relocated and standardized 4A verified artifact |
| 10 | `move` | verified | `outputs/A2_EmoViS/artifacts/summary_A2_EmoViS.csv` | `artifacts/verified/4a_A2_emovis_mean_asl/summary_seeds.csv` | Relocated and standardized 4A verified artifact |
| 11 | `move` | verified | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed42` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_42` | Relocated and standardized 4A verified artifact |
| 12 | `move` | verified | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed1` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_1` | Relocated and standardized 4A verified artifact |
| 13 | `move` | verified | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed7` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_7` | Relocated and standardized 4A verified artifact |
| 14 | `move` | verified | `outputs/A3_CB/artifacts/summary_A3_EmoViS_CB.csv` | `artifacts/verified/4a_A3_emovis_mean_asl_cb/summary_seeds.csv` | Relocated and standardized 4A verified artifact |
| 15 | `create` | verified | `-` | `artifacts/verified/4a_A0_baseline_cls_wbce/summary_seeds.csv` | Generated per-seed summary CSV from verified metrics.json |
| 16 | `create` | verified | `-` | `artifacts/verified/4a_A1_text_cls_asl/summary_seeds.csv` | Generated per-seed summary CSV from verified metrics.json |
| 17 | `move` | quarantine | `outputs/C4_Losses/C4_Losses/Loss_ASL_Reference__seed42` | `artifacts/quarantine/c4_loss_asl_reference_duplicate` | Byte-identical duplicate of 4A A2_EmoViS seed 42 test_probs.npy |
| 18 | `git mv` | historical | `outputs/c1-visobert_reproduce` | `artifacts/historical/legacy_reports/c1_visobert_reproduce` | Preserved git-tracked legacy classification reports under standardized name |
| 19 | `git mv` | historical | `outputs/c2-visobert_extended` | `artifacts/historical/legacy_reports/c2_visobert_extended` | Preserved git-tracked legacy classification reports under standardized name |
| 20 | `git mv` | historical | `outputs/c3-asl_emojicb_original` | `artifacts/historical/legacy_reports/c3_asl_emojicb_original` | Preserved git-tracked legacy classification reports under standardized name |
| 21 | `git mv` | historical | `outputs/c4-asl_emojicb_rdrop_extended` | `artifacts/historical/legacy_reports/c4_asl_emojicb_rdrop_extended` | Preserved git-tracked legacy classification reports under standardized name |
| 22 | `move` | historical | `outputs/c3_clean_ensemble/c3_clean_artifacts` | `artifacts/historical/c3_historical_ensemble_06329` | Preserved historical C3 ensemble (0.632941) probability bundle |
| 23 | `move` | historical | `outputs/c3_clean_ensemble/c3_clean_runtime.yaml` | `artifacts/historical/c3_historical_ensemble_06329/c3_clean_runtime.yaml` | Preserved runtime config for C3 reconstruction |
| 24 | `move` | historical | `outputs/C3_Backbone/C3_Backbone` | `artifacts/historical/auxiliary_single_seed/c3_backbone` | Preserved single-seed backbone ablation predictions |
| 25 | `move` | historical | `outputs/C4_Losses/C4_Losses` | `artifacts/historical/auxiliary_single_seed/c4_losses` | Preserved single-seed loss ablation predictions |
| 26 | `move` | historical | `outputs/C6a_MulSupCon/C6a_MulSupCon` | `artifacts/historical/auxiliary_single_seed/c6a_mulsupcon` | Preserved single-seed MulSupCon ablation predictions |
| 27 | `move` | historical | `outputs/strategy_b_prelaunch` | `artifacts/historical/strategy_b_prelaunch` | Preserved Strategy B offline prelaunch evidence |
| 28 | `move` | quarantine | `outputs/c3_clean` | `artifacts/quarantine/c3_clean_stale_and_mixed` | Mixed flat predictions (25 duplicates, 3 misnamed ensembles), stale pre-2ee0104 audits, mismatched TACO/bootstrap reports |
| 29 | `move` | quarantine | `outputs/final_evaluation` | `artifacts/quarantine/final_evaluation_underfit_c3_clean` | Superseded underfit c3_clean runs (lr=2e-5, max_len=128) and collapsed R-Drop runs |
| 30 | `move` | quarantine | `outputs/C3_Backbone/Gemini_35_flash_lite` | `artifacts/quarantine/gemini_35_flash_lite_mismatched_100` | Rate-limited 100-sample LLM run with targets mismatched against canonical first 100 test rows |
| 31 | `move` | quarantine | `data/docs` | `artifacts/quarantine/duplicate_data_docs` | Byte-identical duplicate of top-level docs/ |
| 32 | `move` | quarantine | `data/vigoemotions_extended/train - extended.csv` | `artifacts/quarantine/duplicate_extended_train_csv/train - extended.csv` | Byte-identical duplicate of data/vigoemotions_extended/train.csv |
| 33 | `move` | quarantine | `scratch` | `artifacts/quarantine/scratch_debug_files` | Temporary debug files and local uv cache directory |
| 34 | `move` | quarantine | `log.txt` | `artifacts/quarantine/root_legacy_logs/log.txt` | Legacy root training log file |
| 35 | `move` | quarantine | `output.txt` | `artifacts/quarantine/root_legacy_logs/output.txt` | Empty legacy root output file (0 bytes) |
| 36 | `git rm --cached` | quarantine | `outputs/c3_clean` | `artifacts/quarantine/c3_clean_stale_and_mixed` | Removed stale outputs/c3_clean from git tracking while preserving physical files in quarantine |
| 37 | `move` | quarantine | `outputs/A0_Baseline/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A0_Baseline/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 38 | `move` | quarantine | `outputs/A0_Baseline/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A0_Baseline/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 39 | `move` | quarantine | `outputs/A1_ASL/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A1_ASL/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 40 | `move` | quarantine | `outputs/A1_ASL/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A1_ASL/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 41 | `move` | quarantine | `outputs/A2_EmoViS/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A2_EmoViS/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 42 | `move` | quarantine | `outputs/A2_EmoViS/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A2_EmoViS/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 43 | `move` | quarantine | `outputs/A3_CB/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A3_CB/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 44 | `move` | quarantine | `outputs/A3_CB/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/A3_CB/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 45 | `move` | quarantine | `outputs/C3_Backbone/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/C3_Backbone/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 46 | `move` | quarantine | `outputs/C3_Backbone/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/C3_Backbone/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 47 | `move` | quarantine | `outputs/C4_Losses/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/C4_Losses/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 48 | `move` | quarantine | `outputs/C4_Losses/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/C4_Losses/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 49 | `move` | quarantine | `outputs/C6a_MulSupCon/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/C6a_MulSupCon/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 50 | `move` | quarantine | `outputs/C6a_MulSupCon/__results___files` | `artifacts/quarantine/kaggle_notebook_render_artifacts/C6a_MulSupCon/__results___files` | Kaggle notebook wrapper metadata/render artifacts |
| 51 | `move` | quarantine | `outputs/c3_clean_ensemble/__huggingface_repos__.json` | `artifacts/quarantine/kaggle_notebook_render_artifacts/c3_clean_ensemble/__huggingface_repos__.json` | Kaggle notebook wrapper metadata/render artifacts |
| 52 | `rmdir_empty` | cleanup | `.agents` | `-` | Removed empty .agents directory |

## Rollback Instructions

To revert the directory reorganization:

1. Reverse every `move` operation above by moving `Destination Path` back to `Source Path`.
2. Restore git-tracked files moved with `git mv` or `git rm --cached`:
   ```powershell
   git reset HEAD outputs/ artifacts/historical/legacy_reports/ .gitignore
   git checkout -- outputs/ artifacts/historical/legacy_reports/
   ```
3. Remove `outputs/README.md` if reverting `outputs/` to its pre-audit state.
