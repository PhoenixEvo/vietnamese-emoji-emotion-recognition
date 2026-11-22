# Phase B — Experiment and Artifact Provenance Audit

**Audit Date:** 2026-11-22  
**Machine-Readable Registry:** [artifact_registry.json](file:///c:/Users/Admin/Documents/FUTURE/NLPR/Project/vietnamese-emoji-emotion-recognition/reports/repository_audit/artifact_registry.json) (`1,010` indexed artifacts in `outputs/`)

---

## 1. Provenance Status Summary

| Status | Count in Registry | Description |
|---|---:|---|
| `VERIFIED` | 122 | Sufficient provenance exists (source code/notebook, config, checkpoints, val/test probabilities, targets, thresholds, metrics, or immutable prelaunch records) and all consistency checks pass. |
| `PARTIALLY_VERIFIED` | 153 | Key artifacts exist and match ground truth / reported metrics, but checkpoints, `val_probs.npy`, sample IDs, or exact hyperparameters are missing locally. |
| `OBSOLETE` | 699 | Reproducible artifacts from superseded/underfit runs (`outputs/final_evaluation/` `lr=2e-5` runs and pre-`2ee0104` stale audit snapshots in `outputs/c3_clean/`). |
| `DUPLICATE` | 26 | Exact byte-for-byte SHA256 duplicates of artifacts already stored in a canonical directory (`outputs/c3_clean/predictions/` and `Loss_ASL_Reference__seed42`). |
| `MISMATCHED` | 10 | Direct evidence demonstrates incorrect labeling, cross-regime mixing, incompatible evaluation protocol, or target mismatch. |
| `MISSING_LOCALLY` | External | Reported in manuscript (`C0=0.6297`, `C1=0.6298`, `C2=0.6274`), stored in Kaggle dataset `nhatphatnguyen/emovis-decisive` (5.86 GB), not present locally. |

---

## 2. Model Checkpoint Provenance (12 `.pt` Files)

All 12 `.pt` files locally present in `outputs/` originate from the **4A Kaggle notebooks** (`notebooks/EmoViS_A0_Baseline_Clean.ipynb` through `EmoViS_A3_CB.ipynb`). No `.pt` checkpoints are present locally for `Historical C3 Ensemble`, `FinalEval`, `C3_Backbone`, `C4_Losses`, `C6a_MulSupCon`, or `C0`/`C1`/`C2`.

| Experiment & Seed | Path | Size (Bytes) | `SHA256` (16 hex) | Best Epoch | Saved Val MF1 (Tuned) | State-Dict Keys | Head / Projection Architecture | Provenance Status |
|---|---|---:|---|---:|---:|---:|---|---|
| `A0_Baseline_Clean` seed 42 | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed42/best_checkpoint.pt` | 390,417,637 | `3e2237df52379634` | 7 | 0.635463 | 201 | `CleanTextViSoBERT` (CLS/`pooler_output`, `classifier (28,768)`) | `VERIFIED` (4A context) |
| `A0_Baseline_Clean` seed 1 | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed1/best_checkpoint.pt` | 390,417,637 | `041174d90bf6bbd8` | 12 | 0.637432 | 201 | `CleanTextViSoBERT` (CLS/`pooler_output`, `classifier (28,768)`) | `VERIFIED` (4A context) |
| `A0_Baseline_Clean` seed 7 | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed7/best_checkpoint.pt` | 390,417,637 | `6dd466a700fe16a9` | 11 | 0.641707 | 201 | `CleanTextViSoBERT` (CLS/`pooler_output`, `classifier (28,768)`) | `VERIFIED` (4A context) |
| `A1_ASL` seed 42 | `outputs/A1_ASL/artifacts/A1_ASL__seed42/best_checkpoint.pt` | 390,417,637 | `6f0bc141a94c4fa5` | 3 | 0.633652 | 201 | `CleanTextViSoBERT` (CLS/`pooler_output`, `classifier (28,768)`) | `VERIFIED` (4A context) |
| `A1_ASL` seed 1 | `outputs/A1_ASL/artifacts/A1_ASL__seed1/best_checkpoint.pt` | 390,417,637 | `acc09dd8828cc42f` | 3 | 0.635016 | 201 | `CleanTextViSoBERT` (CLS/`pooler_output`, `classifier (28,768)`) | `VERIFIED` (4A context) |
| `A1_ASL` seed 7 | `outputs/A1_ASL/artifacts/A1_ASL__seed7/best_checkpoint.pt` | 390,417,637 | `1672149d3cd32e82` | 3 | 0.633175 | 201 | `CleanTextViSoBERT` (CLS/`pooler_output`, `classifier (28,768)`) | `VERIFIED` (4A context) |
| `A2_EmoViS` seed 42 | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed42/best_checkpoint.pt` | 396,071,945 | `2c2dd1739b6d5e1a` | 3 | 0.636941 | 207 | `CleanEmojiViSoBERT` (`Linear->LayerNorm->GELU` at `emoji_projection.1`) | `VERIFIED` (4A context) |
| `A2_EmoViS` seed 1 | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed1/best_checkpoint.pt` | 396,071,945 | `7f5dd0318f345694` | 3 | 0.636332 | 207 | `CleanEmojiViSoBERT` (`Linear->LayerNorm->GELU` at `emoji_projection.1`) | `VERIFIED` (4A context) |
| `A2_EmoViS` seed 7 | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed7/best_checkpoint.pt` | 396,071,945 | `ecbda25cdc42029b` | 3 | 0.631552 | 207 | `CleanEmojiViSoBERT` (`Linear->LayerNorm->GELU` at `emoji_projection.1`) | `VERIFIED` (4A context) |
| `A3_EmoViS_CB` seed 42 | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed42/best_checkpoint.pt` | 396,071,945 | `b487fd98dd6f12c5` | 3 | 0.636887 | 207 | `CleanEmojiViSoBERT` (`Linear->LayerNorm->GELU` at `emoji_projection.1`) | `VERIFIED` (4A context) |
| `A3_EmoViS_CB` seed 1 | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed1/best_checkpoint.pt` | 396,071,945 | `ef6dcde65d60252b` | 3 | 0.637731 | 207 | `CleanEmojiViSoBERT` (`Linear->LayerNorm->GELU` at `emoji_projection.1`) | `VERIFIED` (4A context) |
| `A3_EmoViS_CB` seed 7 | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed7/best_checkpoint.pt` | 396,071,945 | `9335901428aa4568` | 3 | 0.632405 | 207 | `CleanEmojiViSoBERT` (`Linear->LayerNorm->GELU` at `emoji_projection.1`) | `VERIFIED` (4A context) |

**Critical Checkpoint Compatibility Finding:** All 6 emoji-branch checkpoints (`A2_EmoViS`, `A3_EmoViS_CB`) store `emoji_projection.1.weight` / `emoji_projection.1.bias` (because `CleanEmojiViSoBERT` uses `Linear -> LayerNorm -> GELU`), and use top-level key `state_dict` with backbone prefix `bert.*`. In contrast, `src/c3_clean/model.py`, `src/model_emoji.py`, `scripts/run_decisive_ablations.py`, and `scripts/strategy_b_campaign.py` expect `Linear -> GELU -> LayerNorm` (`emoji_projection.2.*` is LayerNorm). Direct loading without key/architecture adaptation fails.

---

## 3. Experiment Group Provenance Breakdown

### Group 1: Historical C3 Ensemble (`outputs/c3_clean_ensemble/c3_clean_artifacts/`)
- **Status:** `PARTIALLY_VERIFIED` (Scientifically valid historical probability bundle; checkpoints absent).
- **Source Provenance:** Reconstructed on Kaggle by `notebooks/C3_ensemble_clean_Kaggle.ipynb` (`P1` finalizer) from `/kaggle/input/datasets/nhatphatnguyen/vigoemo-artifacts/` bundles `ASL_Emoji_CB__seed42`, `ASL_Emoji_CB_ensemble_seed1`, and `ASL_Emoji_CB_ensemble_seed7`.
- **Evidence:** All 3 seeds + ensemble contain `val_probs.npy`, `val_targets.npy`, `test_probs.npy`, `test_targets.npy`, `thresholds.json`, `metrics_exact.json`, and `per_class_metrics.csv`. Target matrices exactly match canonical `val.csv` and `test.csv`. Recomputes manuscript `Macro-F1 = 0.6329413412542984` (`mAP = 0.6878154928036758`).
- **Missing:** `.pt` checkpoints (`checkpoint_architecture_verification.passed = false`, reason `checkpoint_absent`), original training logs/configs, and original sample IDs inside the source bundle.

### Group 2: 4A Controlled-Hyperparameter Notebook Runs (`outputs/A0_Baseline`, `A1_ASL`, `A2_EmoViS`, `A3_CB`)
- **Status:** `VERIFIED` within the 4A notebook context.
- **Evidence:** Complete seed bundles for seeds `42`, `1`, `7` containing checkpoints, embedded `ABLATION_CONFIG`, `val_probs.npy`, `test_probs.npy`, `val_targets.npy`, `test_targets.npy`, `thresholds.json`, `training_history.csv`, `classification_report.csv`, and `metrics.json`.
- **Known Scientific Caveat:** `A0` and `A1` use CLS/`pooler_output`, whereas `A2` and `A3` switch simultaneously to masked mean pooling + Emoji2Vec branch (`Linear -> LayerNorm -> GELU`). Epoch selection used val-tuned Macro-F1 rather than fixed-0.5 Macro-F1. Not directly comparable to `Historical C3` (`0.6329`) or `C0`/`C1`/`C2`.

### Group 3: Superseded `c3_clean` Runs (`outputs/final_evaluation/c3_clean_artifacts/experiments/`)
- **Status:** `OBSOLETE`.
- **Evidence:** Executed at Kaggle commit `cbdd6a0` using `configs/c3_clean.yaml` (`lr=2e-5`, `max_length=128`, no `replacing_emojis`, unweighted BCE for `A0_controlled_text_BCE`). Contains 15 seed directories (`A0_controlled_text_BCE`, `A1_controlled_text_ASL`, `A2_controlled_ASL_Emoji`, `A2_RDrop_03`, `A2_RDrop_10`, plus 696 files including per-epoch `epochs/` dumps). Underfit (`0.55–0.57` MF1) and collapsed R-Drop (`0.50` / `0.29`).

### Group 4: Contaminated Flat Predictions Folder (`outputs/c3_clean/predictions/`)
Every single `.npy` file in `outputs/c3_clean/predictions/` is either a `DUPLICATE` copied from another directory or a `MISMATCHED` / ambiguous ensemble average lacking paired `val_probs.npy` or `thresholds.json`:

| Filename in `outputs/c3_clean/predictions/` | `SHA256` (16 hex) | Exact Canonical Source (`duplicate_of` / Component Provenance) | Status |
|---|---|---|---|
| `A0_Baseline_Clean_seed{42,1,7}_test_probs.npy` | `f8b40cbf6f6ba2aa`, `645d092df96d3bf1`, `d469846c24401cf9` | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed{42,1,7}/test_probs.npy` (4A Series) | `DUPLICATE` |
| `A0_Baseline-Clean_seed{42,1,7}_test_probs.npy` | `4fbd01e5479b49e5`, `ee32a087be8468b8`, `fceb8109782998c0` | `outputs/final_evaluation/.../A0_controlled_text_BCE/seed{42,1,7}/test_probs.npy` (Underfit `c3_clean`) | `DUPLICATE` |
| `A1_ASL_seed{42,1,7}_test_probs.npy` | `852d820d9b146d4c`, `d45a4b2230c9c60c`, `eea521b57d4d96b4` | `outputs/A1_ASL/artifacts/A1_ASL__seed{42,1,7}/test_probs.npy` (4A Series) | `DUPLICATE` |
| `A2_EmoViS_seed{42,1,7}_test_probs.npy` | `6b47f4e519a35fc0`, `d8bf8b5d37aacf94`, `70bd0f55223e6540` | `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed{42,1,7}/test_probs.npy` (4A Series) | `DUPLICATE` |
| `A2r_EmoViS_RDrop0.3_seed{42,1,7}_test_probs.npy` | `477e668c82e61167`, `4e8e7cb38414825e`, `ccf1286abf4eb712` | `outputs/final_evaluation/.../A2_RDrop_03/seed{42,1,7}/test_probs.npy` (Underfit `c3_clean`) | `DUPLICATE` |
| `A2r_EmoViS_RDrop1.0_seed{42,1,7}_test_probs.npy` | `43dc1dc8513cc5dc`, `a4191c893b43538e`, `a5c32ad4a2af161f` | `outputs/final_evaluation/.../A2_RDrop_10/seed{42,1,7}/test_probs.npy` (Collapsed `c3_clean`) | `DUPLICATE` |
| `A3_EmoViS_CB_seed{42,1,7}_test_probs.npy` | `25c690c0af532df8`, `a27ad09e13622ab3`, `c39615cd77d3de15` | `outputs/A3_CB/artifacts/A3_EmoViS_CB__seed{42,1,7}/test_probs.npy` (4A Series) | `DUPLICATE` |
| `A3_EmoViS+CB_seed{42,1,7}_test_probs.npy` | `238ce7e5064fd51f`, `92ca3fb82d8c110b`, `ab99920a4251d654` | `outputs/c3_clean_ensemble/c3_clean_artifacts/seed{42,1,7}/test_probs.npy` (Historical C3) | `DUPLICATE` |
| `test_labels.npy` | `fad3bbbb70b04230` | `outputs/A0_Baseline/artifacts/A0_Baseline_Clean__seed1/test_targets.npy` | `DUPLICATE` |
| `ensemble_a2_test_probs.npy` | `99cc7fa7835bea4f` | Exact mean (`max_diff = 0.0`) of `final_evaluation` `A2_controlled_ASL_Emoji` seeds 42,1,7 (NOT 4A `A2_EmoViS`) | `MISMATCHED` |
| `ensemble_emovis_test_probs.npy` | `26f3b234aa2384ba` | Exact mean (`max_diff = 0.0`) of 4A `A2_EmoViS` seeds 42,1,7 (no CB, despite generic `emovis` name) | `MISMATCHED` |
| `ensemble_emoviscb_test_probs.npy` | `6d25e93aa334b478` | Exact mean (`max_diff = 0.0`) of 4A `A3_EmoViS_CB` seeds 42,1,7 (`mAP = 0.687507`), NOT Historical C3 (`0.687815`) | `MISMATCHED` |

### Group 5: Stale or Mismatched Reports in `outputs/c3_clean/`
- `data_audit.json`, `data_discrepancies.md`, `final_discrepancy_report.md`, `experiment_manifest.csv`: `OBSOLETE` (generated at commit `0dc62d4`, falsely report local `test.csv` has duplicate label `12` and that Historical C3 arrays are missing).
- `taco_cosine_stats.json`: `MISMATCHED` (computed from `final_evaluation` `A2_controlled_ASL_Emoji/seed42` on uncleaned `test.csv`, `max_length=128`, but attributed in `paper_numbers_summary.md` to 4A `A2-EmoViS (seed 42)`).
- `bootstrap_results.csv` & `paper_numbers_summary.md`: `MISMATCHED` (paired bootstrap run at fixed threshold `0.5` comparing single seed 42 against 4A A3 ensemble; `A0_Baseline_Clean` per-seed tuned MF1 differs slightly from `outputs/A0_Baseline/artifacts/*/metrics.json`).

### Group 6: Auxiliary Single-Seed & Legacy CSV-Only Outputs
- `outputs/C3_Backbone/` (`phobert-base`, `phobert-large`, `xlm-roberta-base`, `videberta-base`): `PARTIALLY_VERIFIED` (test probs & targets only, `seed=42`, no `val_probs.npy` or checkpoints).
- `outputs/C3_Backbone/Gemini_35_flash_lite/`: `MISMATCHED` (`(100, 28)` subset; `test_targets.npy` does not match first 100 canonical rows; `MF1-0.5 = 0.0038`).
- `outputs/C4_Losses/`: `PARTIALLY_VERIFIED` (`seed=42` test probs only), except `Loss_ASL_Reference__seed42/test_probs.npy` (`SHA256: 6b47f4e519a35fc0`) which is a `DUPLICATE` of `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed42/test_probs.npy`.
- `outputs/C6a_MulSupCon/`: `PARTIALLY_VERIFIED` (`seed=42` test probs only).
- `outputs/c1-visobert_reproduce/`, `c2-visobert_extended/`, `c3-asl_emojicb_original/`, `c4-asl_emojicb_rdrop_extended/`: `PARTIALLY_VERIFIED` (CSV reports only; no checkpoints or `.npy` arrays).
- `outputs/strategy_b_prelaunch/`: `VERIFIED` (immutable offline Strategy B hash & split inventories).
