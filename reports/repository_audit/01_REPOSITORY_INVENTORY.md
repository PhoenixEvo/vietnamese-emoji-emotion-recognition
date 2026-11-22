# Phase A — Repository Inventory

**Audit Date:** 2026-11-22  
**Repository Root:** `c:\Users\Admin\Documents\FUTURE\NLPR\Project\vietnamese-emoji-emotion-recognition`  
**Git Branch & HEAD:** `main...origin/main` @ `d27ba33` (`Fix transformers version to 4.52.4 for reproducibility`)

---

## 1. Git Status Summary

### Modified Tracked Files (Preserved Untouched)
- `notebooks/C4_Loss_Comparison.ipynb` (working-tree modification with LF/CRLF line-ending warning)
- `notebooks/C6a_MulSupCon.ipynb` (working-tree modification with LF/CRLF line-ending warning)

### Untracked Paths (`git status --short`)
- Strategy B campaign docs, scripts, notebook, and tests:
  - `docs/STRATEGY_B_NOTEBOOK_HANDOFF.md`
  - `docs/STRATEGY_B_PRELAUNCH_20261029.md`
  - `notebooks/EmoViS_Strategy_B_T4x2.ipynb`
  - `scripts/build_strategy_b_notebook.py`
  - `scripts/collect_strategy_b_prelaunch.ps1`
  - `scripts/strategy_b_campaign.py`
  - `tests/test_strategy_b_notebook.py`
- Experiment output directories and files:
  - `outputs/A0_Baseline/` (30 files, 1,173.07 MB)
  - `outputs/A1_ASL/` (30 files, 1,173.07 MB)
  - `outputs/A2_EmoViS/` (31 files, 1,190.03 MB)
  - `outputs/A3_CB/` (31 files, 1,190.03 MB)
  - `outputs/C3_Backbone/` (16 files, 1.29 MB)
  - `outputs/C4_Losses/` (18 files, 2.10 MB)
  - `outputs/C6a_MulSupCon/` (5 files, 0.36 MB)
  - `outputs/c3_clean/histogram_A0_vs_A1.png`
  - `outputs/c3_clean_ensemble/` (80 files, 10.90 MB)
  - `outputs/final_evaluation/` (696 files, 72.78 MB)
  - `outputs/strategy_b_prelaunch/` (12 files, 0.01 MB)
- Temporary scratch folder:
  - `scratch/` (16 non-cache files, 0.46 MB, plus `scratch/emovis_uv_cache/`)

---

## 2. Repository Directory Tree

```text
vietnamese-emoji-emotion-recognition/
├── .agent/                         # Project rules (AGENTS.md), context, tasks, paper review template
├── .agents/                        # Empty directory
├── configs/                        # 9 YAML configurations
│   ├── c3_clean.yaml               # Config for src/c3_clean pipeline
│   ├── visobert_baseline.yaml      # Legacy Phase 1 baseline config (Modal)
│   ├── visobert_baseline_fp32.yaml
│   ├── visobert_c3_full.yaml
│   ├── visobert_emoji.yaml
│   ├── visobert_rdrop.yaml
│   ├── visobert_taco.yaml
│   ├── visobert_taco_emoji.yaml
│   └── visobert_threshold_opt.yaml
├── data/                           # Gitignored datasets and resources
│   ├── docs/                       # Byte-identical duplicate of top-level docs/ (6 files)
│   ├── emoji2vec.bin               # Pretrained Emoji2Vec binary (1,661 vectors x 300d; 2,004,122 bytes)
│   ├── vigoemotions/               # Official split CSVs: train (16,531), val (2,066), test (2,067)
│   └── vigoemotions_extended/      # Extended training CSVs (19,785 rows) + legacy test.csv (with dup label 12) + dataset_V1.xlsx
├── docs/                           # Preprocessing resources & Kaggle execution guides
│   ├── C3_KAGGLE_DISTRIBUTED_RUNS.md
│   ├── C3_KAGGLE_UPLOAD_CHECKLIST.md
│   ├── STRATEGY_B_NOTEBOOK_HANDOFF.md
│   ├── STRATEGY_B_PRELAUNCH_20261029.md
│   ├── emojis.json                 # Emoji-to-Vietnamese text dictionary (10,832 bytes)
│   ├── label_dict.json             # Index 0..27 -> emotion name mapping (634 bytes)
│   ├── patterns.json               # Regex patterns for emoticon/punctuation normalization (361 bytes)
│   └── teencode4.txt               # Vietnamese teencode mappings (6,621 bytes)
├── models/                         # 6 legacy Phase 1/2 Kaggle/Colab notebooks (ViSoBERT*.ipynb)
├── notebooks/                      # 17 notebooks (4A ablations, C3/C4/C6a, decisive ablations, Strategy B, appendix)
│   ├── EmoViS_A0_Baseline_Clean.ipynb
│   ├── EmoViS_A1_ASL.ipynb
│   ├── EmoViS_A2_EmoViS.ipynb
│   ├── EmoViS_A3_CB.ipynb
│   ├── C3_Backbone_LLM.ipynb
│   ├── C3_ensemble_clean_Kaggle.ipynb
│   ├── C4_Loss_Comparison.ipynb
│   ├── C6a_MulSupCon.ipynb
│   ├── EmoViS_Decisive_Ablations_Kaggle.ipynb
│   ├── EmoViS_Strategy_B_T4x2.ipynb
│   ├── Final_Evaluation_Kaggle.ipynb
│   └── appendix/ (nb1..nb6)
├── outputs/                        # 15 experiment result directories (~4.82 GB total)
├── reports/
│   └── repository_audit/           # Created in Stage 1 audit (read-only over existing repo)
├── scratch/                        # Temporary debug files and uv cache
├── scripts/                        # 8 CLI/utility scripts
│   ├── build_strategy_b_notebook.py
│   ├── collect_strategy_b_prelaunch.ps1
│   ├── download_ckpt.py
│   ├── download_emoji2vec.py
│   ├── extract_taco_embeddings.py
│   ├── run_decisive_ablations.py
│   ├── strategy_b_campaign.py
│   └── upload_data.py
├── src/                            # Two separate Python package trees
│   ├── __init__.py, config.py, data.py, losses.py, metrics.py, model.py, model_emoji.py, preprocess.py, train.py, utils.py
│   └── c3_clean/                   # __init__.py, data_audit.py, evaluation.py, losses.py, model.py, preprocessing.py, run_experiments.py, statistics.py, training.py
├── tests/
│   └── test_strategy_b_notebook.py
├── modal_app.py                    # Legacy Modal A100 runner for src/train.py
├── README.md                       # Legacy Modal Phase 1/2 documentation
├── requirements.txt                # Loose version bounds (emoji==2.15.0 pinned)
├── log.txt                         # Legacy log file (9,067 bytes)
└── output.txt                      # Empty file (0 bytes)
```

---

## 3. Environment & Dependency Audit

| Environment Context | Python | PyTorch / CUDA | Transformers | NumPy / Pandas | scikit-learn | emoji / gensim | Hardware Observed |
|---|---|---|---|---|---|---|---|
| **Local Windows Orchestration** (observed 2026-11-22) | `3.11` (WindowsApps Store Python) | CPU-only inspection (`torch` slow DLL scan avoided in audit scripts) | Not invoked locally | `1.26.4` / `2.3.3` | Not invoked locally | `emoji 2.15.0` | Windows host (no remote server/GPU executed) |
| **Kaggle Historical & FinalEval** (`outputs/c3_clean_ensemble/.../environment.json`, `outputs/final_evaluation/.../environment.json`) | `3.12.13` (`Linux-6.12.90+-x86_64-with-glibc2.35`) | `2.10.0+cu128` / CUDA `12.8` | `5.0.0` | `2.0.2` / `2.3.3` | `1.6.1` | `2.15.0` / `4.4.0` | `2x Tesla T4` |
| **Pinned Strategy B / Decisive Ablations Target** (`d27ba33`, `scripts/strategy_b_campaign.py`) | Kaggle Python 3.10–3.12 | Kaggle CUDA | `4.52.4` (`tokenizers==0.21.4`) | Locked at preflight | Locked at preflight | `2.15.0` / `4.4.0` (`sentencepiece==0.2.0`) | `2x Tesla T4` (`DataParallel`) |
| **Legacy `requirements.txt`** | `3.10+` | `>=2.2.0` | `>=4.40.0` | `>=1.24.0` / `>=2.0.0` | `>=1.3.0` | `emoji==2.15.0` / `>=4.3.0` | Modal A100 |

---

## 4. Major Implementations & Competing Lineages

The repository contains **four mutually incompatible training/evaluation implementations**. None of the older lineages was retired when newer ones were added.

| Lineage | Entry Points & Modules | Text Normalization & Emoji Handling | Pooling & Model Architecture | Loss & Class Weighting | Epoch Selection & Thresholding | Status & Usage |
|---|---|---|---|---|---|---|
| **1. Legacy Phase 1/2 (`src/` + `modal_app.py`)** | `modal_app.py`, `src/train.py`, `src/data.py`, `src/preprocess.py`, `src/model.py`, `src/model_emoji.py`, `src/losses.py`, `src/metrics.py`, `configs/visobert_*.yaml` | `clean_text` **omits** `replacing_emojis` (keeps raw emoji); `max_length=200`. `src/model_emoji.py` extracts codepoints (`ch in EMOJI_DATA`), excludes OOV from mean, and **zero-gates** zero emoji inputs (`h_emoji * has_emoji`). | CLS / `pooler_output` pooling. `ViSoBertMultiLabel` concatenates `768+300`; `EmojiAwareViSoBERT` uses `Linear(300,768)->GELU->LayerNorm` + `self.bert` prefix. | `BCEWithLogitsLoss(pos_weight)` or `AsymmetricLoss` (no CB). `src/train.py` only instantiates `ViSoBertMultiLabel` and `build_bce_loss` (unused `use_taco`/`use_rdrop`/`use_emoji_branch` flags in `TrainConfig`). | Fixed `0.5` val Macro-F1; `src/metrics.py::tune_threshold` sweeps a **single global threshold** `[0.10..0.90]` step `0.05`. | **OBSOLETE / INCOMPLETE**: `src/train.py` ignores C3 toggles in `configs/visobert_*.yaml`; `src/train.py` also hardcodes writes to `checkpoints/baseline_visobert_seed42.pth` and `reports/baseline_classification_report.csv`. |
| **2. "4A" Kaggle Notebooks (`EmoViS_A0..A3`)** | `notebooks/EmoViS_A0_Baseline_Clean.ipynb`, `EmoViS_A1_ASL.ipynb`, `EmoViS_A2_EmoViS.ipynb`, `EmoViS_A3_CB.ipynb` | **Applies** `replacing_emojis(emojis.json)`; `max_len=160`; extracts via `emoji.emoji_list` (max 30 tokens); includes OOV zero vectors in mean; no zero-gate. | **Confounded design**: `A0`/`A1` (`CleanTextViSoBERT`) use `pooler_output`/CLS; `A2`/`A3` (`CleanEmojiViSoBERT`) use **masked mean pooling** + `emoji_projection = Sequential(Linear, LayerNorm, GELU)` (`LayerNorm` at index `1`). | `A0`: WBCE (`pos_weight`); `A1`/`A2`: ASL (`4,0,0.05`); `A3`: ASL + effective-number CB (`beta=0.999`, mean-normalized). | **Re-tunes per-class thresholds on val every epoch** (`0.05..0.94` step `0.01`, clip `[0.15, 0.85]`, min pos `10`); selects `best_epoch` by tuned val Macro-F1 (`lr=5e-5`, 12 epochs, patience 3). | **VERIFIED (4A Series)**: Produced all 12 local `.pt` checkpoints and artifacts in `outputs/A0_Baseline`, `A1_ASL`, `A2_EmoViS`, `A3_CB`. |
| **3. `src/c3_clean` Package (`configs/c3_clean.yaml`)** | `src/c3_clean/run_experiments.py`, `data_audit.py`, `preprocessing.py`, `model.py`, `losses.py`, `training.py`, `evaluation.py`, `statistics.py`, `notebooks/C3_ensemble_clean_Kaggle.ipynb`, `Final_Evaluation_Kaggle.ipynb` | `ImmutablePreprocessor` **omits** `replacing_emojis` (keeps raw emoji); `max_length=128`; extracts via `emoji.emoji_list` + strips variation selectors (`\ufe0e`, `\ufe0f`); includes OOV zeros in mean unless all OOV. | Consistent masked mean pooling for `MeanPooledTextViSoBERT` and `EmojiAwareViSoBERT`; `emoji_projection = Sequential(Linear, GELU, LayerNorm)` (`LayerNorm` at index `2`); `self.text_encoder` prefix. | **Configuration bug**: `A0_controlled_text_BCE` uses **unweighted** `nn.BCEWithLogitsLoss()`; `A1..A3` use ASL (`4,0,0.05`) +/- CB; `lr=2e-5`, max `10` epochs, patience `3`. | Re-tunes per-class val thresholds every epoch; selects `best_epoch` by tuned val Macro-F1. | **OBSOLETE TRAINING / VALID AUDIT UTILS**: Training runs underfit (`0.55–0.57` MF1), while `data_audit.py`, `evaluation.py`, `statistics.py`, and `model.py::verify_canonical_state_dict` provide useful validation primitives. |
| **4. Decisive Ablations & Strategy B (`scripts/`)** | `scripts/run_decisive_ablations.py`, `scripts/strategy_b_campaign.py`, `scripts/build_strategy_b_notebook.py`, `notebooks/EmoViS_Decisive_Ablations_Kaggle.ipynb`, `notebooks/EmoViS_Strategy_B_T4x2.ipynb` | Controlled `replace_emoji_with_text` (`True` for C0/A0, C1/Exp1, B-A3; `False` for C2/Exp2); `max_length=160`; `ch in EMOJI_DATA` character extraction; includes OOV zeros in mean; no zero-gate. | Consistent `MaskedMeanPooling` for both `BaselineModel` and `EmojiBranchModel`; `emoji_projection = Sequential(Linear, GELU, LayerNorm)` (`LayerNorm` at index `2`); `self.backbone` prefix. | `C0`/`C1`/`C2`/`B-C0`/`B-C1`: WBCE (`pos_weight = (N - n_k) / n_k`); `B-A3`: ASL (`4,0,0.05`) + effective-number CB (`beta=0.999`, mean 1). | Selects `best_epoch` strictly by **fixed `0.5` val Macro-F1** (`lr=5e-5`, 12 epochs, patience 3); optimizes per-class thresholds once after loading best checkpoint. | **ACTIVE CANONICAL CAMPAIGN LINEAGE**: Produced reported `C0=0.6297`, `C1=0.6298`, `C2=0.6274` (on Kaggle, missing locally) and defines the unexecuted Strategy B (`B-C0`, `B-C1`, `B-A3`) campaign. |

### Supporting & Auxiliary Scripts
- `scripts/extract_taco_embeddings.py`: Standalone Kaggle script copying `EmojiAwareViSoBERT` from `src/c3_clean/model.py` (`max_length=128`), searching `outputs/` or `/kaggle/input` for `A2_controlled_ASL_Emoji` + `seed42` and running inference on **uncleaned** `test.csv` text to write `outputs/c3_clean/taco_cosine_stats.json`.
- `scripts/download_ckpt.py`, `scripts/upload_data.py`, `scripts/download_emoji2vec.py`: Modal/Emoji2Vec helper scripts.
- `scripts/collect_strategy_b_prelaunch.ps1`: Offline/online read-only Kaggle evidence collector for Strategy B.
- `notebooks/C3_Backbone_LLM.ipynb`, `notebooks/C4_Loss_Comparison.ipynb`, `notebooks/C6a_MulSupCon.ipynb`: Single-seed (`seed=42`) auxiliary Kaggle ablations.
- `notebooks/appendix/nb1_extended_metrics.ipynb` .. `nb6_augmented_data_perclass.ipynb`: Paper appendix notebooks reading directly from `outputs/c3_clean/predictions/`.

---

## 5. Duplicate Implementations & Files Detected

1. **Duplicate Preprocessing/Data/Model/Loss/Metric Logic Across 4 Trees**:
   - `clean_text` implemented separately in `src/preprocess.py`, `src/c3_clean/preprocessing.py`, `scripts/run_decisive_ablations.py`, and notebook cells.
   - `AsymmetricLoss` implemented separately in `src/losses.py`, `src/c3_clean/losses.py`, and notebook cells (embedded into `strategy_b_campaign.py` via `strategy_b_losses.py` inside the notebook payload).
   - `EmojiAwareViSoBERT` / `EmojiBranchModel` defined incompatibly across `src/model_emoji.py`, `src/c3_clean/model.py`, `scripts/run_decisive_ablations.py`, `scripts/extract_taco_embeddings.py`, and 4A notebooks (`CleanEmojiViSoBERT`).
2. **Duplicate Resource Directories**:
   - `data/docs/` (6 files: `C3_KAGGLE_DISTRIBUTED_RUNS.md`, `C3_KAGGLE_UPLOAD_CHECKLIST.md`, `emojis.json`, `label_dict.json`, `patterns.json`, `teencode4.txt`) is 100% byte-identical (`SHA256`) to the corresponding 6 files in `docs/`.
   - `data/vigoemotions_extended/label_dict.json` (`SHA256: 5015c695...`) is byte-identical to `docs/label_dict.json`.
3. **Duplicate Prediction Arrays**:
   - `outputs/c3_clean/predictions/` contains 25 byte-identical duplicate `.npy` files copied from `outputs/A0_Baseline..A3_CB`, `outputs/final_evaluation`, and `outputs/c3_clean_ensemble`, alongside 3 flattened ensemble arrays (`ensemble_a2`, `ensemble_emovis`, `ensemble_emoviscb`) whose filenames do not reveal their provenance.
   - `outputs/C4_Losses/C4_Losses/Loss_ASL_Reference__seed42/test_probs.npy` (`SHA256: 6b47f4e5...`) is a byte-identical copy of `outputs/A2_EmoViS/artifacts/A2_EmoViS__seed42/test_probs.npy`.

---

## 6. Missing Artifacts & Initial Risks

1. **Missing Controlled Decisive Ablation Artifacts Locally**: The `C0` (`0.6297`), `C1` (`0.6298`), and `C2` (`0.6274`) outputs reported in the manuscript (stored in Kaggle dataset `nhatphatnguyen/emovis-decisive`, 5.86 GB) are absent from this repository.
2. **Missing Historical C3 Checkpoints**: `outputs/c3_clean_ensemble/c3_clean_artifacts/` contains the exact historical probability arrays reproducing `Macro-F1 = 0.632941`, but no `.pt` model checkpoints (`checkpoint_absent`) or original sample-ID files were retained in the original Kaggle bundle (`vigoemo-artifacts`).
3. **State-Dict Incompatibility**: The 6 local emoji checkpoints (`outputs/A2_EmoViS`, `outputs/A3_CB`) use `emoji_projection = Sequential(Linear, LayerNorm, GELU)` (`emoji_projection.1.*` is LayerNorm), whereas `src/c3_clean/model.py` and `scripts/run_decisive_ablations.py` define `Sequential(Linear, GELU, LayerNorm)` (`emoji_projection.2.*` is LayerNorm).
4. **No Unified Local CLI for Post-Hoc Evaluation/Ensembling/Verification**: Only `src/c3_clean/run_experiments.py` and `scripts/strategy_b_campaign.py` offer CLI flags, and neither exposes standalone commands for arbitrary checkpoint evaluation, ad-hoc ensemble assembly from specified seed folders, or cross-lineage artifact validation.
