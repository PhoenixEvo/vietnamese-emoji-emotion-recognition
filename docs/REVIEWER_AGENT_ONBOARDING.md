# EmoViS Reviewer Agent Onboarding Guide

This guide equips **Reviewer 01** and **Reviewer 03** engineering agents with a verified, self-consistent workspace for conducting reproducible follow-up analyses and controlled GPU experiments without mismatched checkpoints, dataset leakage, or stale baselines.

---

## 1. Canonical Dataset & Environment Contracts

### 1.1 ViGoEmotions Splits (`data/vigoemotions/`)

Do **not** modify these CSV files or derive thresholds from `test.csv`.

| Split | File | Rows | Positive Labels | Unique IDs | LF-Normalized SHA-256 |
|---|---|---:|---:|---:|---|
| Train | `data/vigoemotions/train.csv` | 16,531 | 31,545 | 16,531 | `9abcb2b7d9fadd9da043a3af43e8ee569f7099d87d20daf39a69e7e1a76c5624` |
| Validation | `data/vigoemotions/val.csv` | 2,066 | 3,958 | 2,066 | `d3a473a65bf10d3d07423306a4324e94c9979d42d58f6a05cceb4cc1cc4fcab0` |
| Test | `data/vigoemotions/test.csv` | 2,067 | 3,942 | 2,067 | `0f5fab6cbb2d02545d074dbd01bb6e3f24b2007ea9f3192305a029b5e17f654a` |

- **Cross-split overlap:** `0` shared comment IDs across `train`/`val`/`test`.
- **Duplicate multi-labels per row:** `0` across all 3 splits (canonical post-`2ee0104` clean splits).
- **Label vocabulary:** `docs/label_dict.json` (`0: amusement` through `27: neutral`, 28 classes total).
- **Emoji embeddings:** `data/emoji2vec.bin` (`1,661` vectors x `300` dimensions).
- **Text resources (`docs/`):** `pattern.txt`, `teencode.txt`, `emojicon.txt`, `label_dict.json` (`data/docs/` duplicate was moved to `artifacts/quarantine/duplicate_data_docs/`).

### 1.2 Environment & Dependencies

- **Emoji library constraint:** Pin `emoji==2.15.0` (verified in `requirements.txt` and `scripts/emovis_cli.py`).
- **Backbone:** `uitnlp/visobert` (`use_fast=False`, SentencePiece tokenizer).
- **CPU-only audit vs. GPU execution:** On local Windows workstations, importing `torch`, `transformers`, `scipy`, or `scikit-learn` can trigger slow security scans. Therefore:
  - `scripts/emovis_cli.py` and `tests/test_reproducibility.py` keep top-level imports restricted to Python stdlib, `numpy`, `pandas`, `emoji`, and `pyyaml` for CPU validation, metric reproduction, ensembling, checkpoint header inspection, and statistical testing.
  - Live ViSoBERT training/inference should be executed on Kaggle (`T4 x2`, `notebooks/EmoViS_Strategy_B_T4x2.ipynb`) or a CUDA-enabled Linux environment.

---

## 2. Repository Directory Map

| Directory | Purpose & Trust Level |
|---|---|
| `artifacts/verified/` | **Verified 4A series baselines & ensembles** (`4a_A0_baseline_cls_wbce`, `4a_A1_text_cls_asl`, `4a_A2_emovis_mean_asl`, `4a_A3_emovis_mean_asl_cb`), each with `seed_42/`, `seed_1/`, `seed_7/`, `summary_seeds.csv`, and CLI-verified `ensemble/`. |
| `artifacts/historical/` | **Historically important but non-directly-comparable outputs**: `c3_historical_ensemble_06329/` (`MF1-opt=0.632941`), `legacy_reports/` (`c1`–`c4` git-tracked CSV reports), `auxiliary_single_seed/` (`c3_backbone`, `c4_losses`, `c6a_mulsupcon`), `strategy_b_prelaunch/`. |
| `artifacts/quarantine/` | **Do NOT use as baselines**: quarantined duplicates, stale `c3_clean` mixed/pre-`2ee0104` outputs, underfit `final_evaluation` runs (`lr=2e-5`), mismatched 100-row `gemini_35_flash_lite_mismatched_100`, temporary `scratch/` files, and Kaggle HTML/JSON render wrappers. |
| `configs/canonical/` | Standardized YAML definitions (`c0_text_wbce.yaml`, `c1_emoji2vec_wbce.yaml`, `c2_raw_unicode_wbce.yaml`, `b_a3_emovis_asl_cb.yaml`, `4a_a3_emovis_asl_cb_historical.yaml`). |
| `scripts/emovis_cli.py` | Unified non-destructive CLI entrypoint with overwrite protection and provenance manifests (`cli_run_record.json`). |
| `scripts/run_decisive_ablations.py`, `scripts/strategy_b_campaign.py`, `notebooks/EmoViS_Strategy_B_T4x2.ipynb` | Controlled C0/C1/C2 and Strategy B Kaggle training implementations (frozen/tested by `tests/test_strategy_b_notebook.py`). |
| `reports/reviewer01/` | Dedicated output directory for **Reviewer 01** deliverables and runs. |
| `reports/reviewer03/` | Dedicated output directory for **Reviewer 03** deliverables and runs. |

---

## 3. Verified Baseline Results Reference

Always cite exact numbers together with their experimental lineage. **Never mix metrics or checkpoints across `4A` and `Historical C3` or `Controlled C0-C2`.**

### 3.1 Verified 4A 3-Seed Ensembles (`artifacts/verified/`)

| Experiment ID | Pooling / Branch / Loss | Ensemble Test MF1 (Val-Tuned) | Ensemble Test MF1 (`0.5`) | Ensemble Test Micro-F1 (Tuned) | Ensemble Test mAP | Architecture Signature |
|---|---|---:|---:|---:|---:|---|
| `4a_A0_baseline_cls_wbce` | CLS, Text-only, WBCE | `0.628027` | `0.624193` | `0.642460` | `0.670846` | `TextViSoBERT (Baseline / MeanPooledText)` |
| `4a_A1_text_cls_asl` | CLS, Text-only, ASL | `0.628802` | `0.599476` | `0.643982` | `0.681764` | `TextViSoBERT (Baseline / MeanPooledText)` |
| `4a_A2_emovis_mean_asl` | Mean, Emoji2Vec, ASL | `0.635711` | `0.608981` | `0.652280` | `0.687371` | `CleanEmojiViSoBERT (4A)` (`Linear->LN->GELU`) |
| `4a_A3_emovis_mean_asl_cb` | Mean, Emoji2Vec, ASL+CB | `0.636837` | `0.610466` | `0.651855` | `0.687507` | `CleanEmojiViSoBERT (4A)` (`Linear->LN->GELU`) |

### 3.2 Historical C3 Ensemble (`artifacts/historical/c3_historical_ensemble_06329/ensemble/`)

- **Ensemble Test MF1 (Val-Tuned):** `0.632941`
- **Ensemble Test MF1 (`0.5`):** `0.630884`
- **Ensemble Test Micro-F1 (Val-Tuned):** `0.648576`
- **Ensemble Test mAP:** `0.687815`
- **Provenance note:** Contains saved `val_probs.npy` / `test_probs.npy` for seeds `42`, `1`, `7` and `ensemble/` (without `.pt` checkpoints locally); target matrices align identically with `val.csv` / `test.csv`.

### 3.3 Controlled C0–C2 Manuscript Baselines (External / Kaggle)

- **Manuscript reported values:** `C0` (textual descriptions + WBCE) = `0.6297`, `C1` (Emoji2Vec + WBCE) = `0.6298`, `C2` (raw Unicode + WBCE) = `0.6274`.
- **Availability constraint:** These probability bundles and checkpoints live on Kaggle (`nhatphatnguyen/emovis-decisive`, 5.86 GB) and are **not present in this local workspace**. Use `configs/canonical/c0_text_wbce.yaml`, `c1_emoji2vec_wbce.yaml`, `c2_raw_unicode_wbce.yaml`, and `b_a3_emovis_asl_cb.yaml` when launching controlled comparisons.

---

## 4. Verified CLI Commands (`scripts/emovis_cli.py`)

All subcommands refuse to overwrite existing protected outputs unless `--overwrite` is explicitly passed, and every run records `cli_execution.log` and `cli_run_record.json` (git SHA, package versions, and input SHA-256 digests).

```powershell
# 1. Validate canonical splits, label dictionary, and Emoji2Vec coverage under all 3 policies
python scripts/emovis_cli.py validate-data `
  --data-dir data/vigoemotions `
  --docs-dir docs `
  --emoji2vec-path data/emoji2vec.bin `
  --output-dir reports/reviewer03/data_check

# 2. Validate prediction/target/ID/threshold/checkpoint integrity for a saved run directory
python scripts/emovis_cli.py validate-artifacts `
  --bundle-dir artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_42 `
  --data-dir data/vigoemotions `
  --output-dir reports/reviewer01/artifact_check_a3_seed42

# 3. Fit validation-only per-class thresholds and compute full test & subgroup metrics
python scripts/emovis_cli.py compute-metrics `
  --val-probs artifacts/historical/c3_historical_ensemble_06329/ensemble/val_probs.npy `
  --val-targets artifacts/historical/c3_historical_ensemble_06329/ensemble/val_targets.npy `
  --test-probs artifacts/historical/c3_historical_ensemble_06329/ensemble/test_probs.npy `
  --test-targets artifacts/historical/c3_historical_ensemble_06329/ensemble/test_targets.npy `
  --data-dir data/vigoemotions `
  --output-dir reports/reviewer01/metrics_hist_c3

# 4. Build an architecture-checked multi-seed probability ensemble
python scripts/emovis_cli.py build-ensemble `
  --seed-dirs artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_42 artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_1 artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_7 `
  --data-dir data/vigoemotions `
  --output-dir reports/reviewer01/rebuilt_a3_ensemble

# 5. Run paired comment-level bootstrap (10,000 draws) & Holm-Bonferroni per-class McNemar tests
python scripts/emovis_cli.py paired-stats `
  --baseline-dir artifacts/verified/4a_A0_baseline_cls_wbce/ensemble `
  --treatment-dir artifacts/verified/4a_A3_emovis_mean_asl_cb/ensemble `
  --data-dir data/vigoemotions `
  --iterations 10000 `
  --seed 42 `
  --output-dir reports/reviewer01/stats_a0_vs_a3

# 6. Inspect checkpoint header & projection ordering on CPU (--dry-run) or evaluate on GPU (omit --dry-run)
python scripts/emovis_cli.py evaluate-checkpoint `
  --checkpoint artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_42/best_checkpoint.pt `
  --config configs/canonical/4a_a3_emovis_asl_cb_historical.yaml `
  --data-dir data/vigoemotions `
  --docs-dir docs `
  --emoji2vec-path data/emoji2vec.bin `
  --output-dir reports/reviewer03/ckpt_inspect_a3_seed42 `
  --dry-run

# 7. Validate training config + freeze dataset hashes (--dry-run), or launch single-seed WBCE training (omit --dry-run)
python scripts/emovis_cli.py train `
  --config configs/canonical/c1_emoji2vec_wbce.yaml `
  --seed 42 `
  --data-dir data/vigoemotions `
  --docs-dir docs `
  --emoji2vec-path data/emoji2vec.bin `
  --output-dir reports/reviewer03/train_c1_seed42 `
  --dry-run
```

> **Note on `asl_cb` (`b_a3_emovis_asl_cb.yaml`) training:** `emovis_cli.py train --dry-run` validates and freezes any canonical config cleanly, while live GPU training with `loss.type: asl_cb` intentionally requires `scripts/strategy_b_campaign.py` or `notebooks/EmoViS_Strategy_B_T4x2.ipynb` (keeping Strategy B gating intact).

---

## 5. Instructions for Reviewer 01 Agent (Losses, Imbalance & Statistical Rigor)

- **Workspace root for new outputs:** Write all Reviewer 01 reports, re-analyses, and tables under `reports/reviewer01/`.
- **Starting verified evidence:**
  - Compare `4a_A0_baseline_cls_wbce` (WBCE) -> `4a_A1_text_cls_asl` (ASL) -> `4a_A2_emovis_mean_asl` (ASL + Emoji2Vec) -> `4a_A3_emovis_mean_asl_cb` (ASL + CB + Emoji2Vec).
  - Observe how fixed-threshold `0.5` MF1 drops sharply under ASL (`0.624193` -> `0.599476`) before validation-only threshold tuning recovers performance (`0.628802`, raising `A3` to `0.636837`).
  - Reference `paired-stats` output (`4a_A0` vs `4a_A3` full test: `delta = +0.008810`, `95% CI = [-0.000361, +0.017936]`, `p_centered = 0.06079`; `4a_A0` vs Historical C3: `delta = +0.004915`, `p_centered = 0.2716`).
- **Secondary single-seed loss ablations:** `artifacts/historical/auxiliary_single_seed/c4_losses/` contains `Loss_Focal_Gamma2__seed42`, `Loss_ASL_WeightedPos__seed42`, and `Loss_BCE_Vanilla__seed42` (note: single-seed only, non-ensemble).
- **Guardrails:**
  - Treat `artifacts/quarantine/c4_loss_asl_reference_duplicate/` as a quarantined byte-identical duplicate of `4a_A2` seed 42 `test_probs.npy`.
  - Treat `artifacts/quarantine/final_evaluation_underfit_c3_clean/` (`lr=2e-5`) and stale R-Drop collapses strictly as non-canonical quarantined history.

---

## 6. Instructions for Reviewer 03 Agent (Emoji Representation, Projection Order & Strategy B)

- **Workspace root for new outputs:** Write all Reviewer 03 analyses and Kaggle/Strategy B run artifacts under `reports/reviewer03/`.
- **Two critical implementation differences you MUST account for:**
  1. **Projection layer ordering:**
     - Verified `4A` checkpoints (`4a_A2`, `4a_A3`, `configs/canonical/4a_a3_emovis_asl_cb_historical.yaml`) use `Linear(300, 768) -> LayerNorm -> GELU` (`emoji_projection.1.weight` is 1D LayerNorm of shape `[768]`).
     - Controlled `C0`/`C1`/`C2` and Strategy B (`scripts/run_decisive_ablations.py`, `scripts/strategy_b_campaign.py`, `src/c3_clean/model.py`, `configs/canonical/c1_emoji2vec_wbce.yaml`, `configs/canonical/b_a3_emovis_asl_cb.yaml`) use `Linear(300, 768) -> GELU -> LayerNorm` (`emoji_projection.2.weight` is 1D LayerNorm).
     - `scripts/emovis_cli.py build-ensemble` and `inspect_checkpoint` automatically inspect `.pt` headers and block mixing incompatible projection orders.
  2. **Emoji extraction policies (`emoji==2.15.0`):**
     - `emoji_list_strip_vs` (`c3_clean` & `4A`): detects emoji in `536` / `2,067` test rows (`25.93%`) with `785 / 976` (`80.43%`) Emoji2Vec token coverage.
     - `char_emoji_data` (`run_decisive_ablations.py` & `strategy_b_campaign.py`): detects emoji in `529` / `2,067` test rows (`25.59%`) with `700 / 960` (`72.92%`) Emoji2Vec token coverage.
     - Always inspect `reports/repository_audit/cli_verification_logs/validate_data/emoji_coverage_comparison.csv` or `compute-metrics` subgroup breakdown (both `emoji_list` and `char_emoji_data` masks) when comparing emoji-present vs. emoji-absent behavior.
- **Subgroup behavior caveat in verified artifacts:**
  - In `4a_A0` vs `4a_A3`, `delta` is `+0.008623` on `emoji_present` (`n=536`, `p_centered=0.4251`) and `+0.009380` on `emoji_absent` (`n=1,531`, `p_centered=0.0868`).
  - In `4a_A0` vs `Historical C3`, `Historical C3` scores `0.603210` vs `4a_A0 = 0.615512` (`delta = -0.012302`) on `emoji_present` (`n=536`).
  - Controlled `B-C0`, `B-C1`, `B-C2`, and `B-A3` Strategy B runs (`notebooks/EmoViS_Strategy_B_T4x2.ipynb`) are required for controlled isolation of emoji branch vs. loss/CB effects under matched `MaskedMeanPooling` and `Linear->GELU->LayerNorm`.

---

## 7. Automated Sanity Check Before Any New Work

Run the CPU-only reproducibility suite before starting any new analysis:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected result: all `19` tests pass (`OK`), verifying dataset LF checksums, 28-label ordering, verified bundle alignment, validation-only threshold enforcement, exact metric reproduction (`0.632941`, `0.636837`), statistical invariants, CLI safety guards, and registry completeness.
