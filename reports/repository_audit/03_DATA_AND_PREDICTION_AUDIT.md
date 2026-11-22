# Phase C — Dataset and Prediction Consistency Audit

**Audit Date:** 2026-11-22  
**Canonical Dataset Directory:** `data/vigoemotions/`

---

## 1. Canonical ViGoEmotions Split Verification

All three official splits in `data/vigoemotions/` were parsed strictly with `pd.read_csv(..., dtype=str, keep_default_na=False)` and `ast.literal_eval`.

| Split | File | Rows | Unique `id`s | Raw Label Entries | Multi-Hot Positives | Duplicate Label Rows | Labels / Comment | Raw File Size (CRLF) | Normalized LF Size | Normalized LF `SHA256` (Matches Kaggle Linux) | Ordered `id` List `SHA256` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Train | `data/vigoemotions/train.csv` | 16,531 | 16,531 | 31,545 | 31,545 | 0 | 1.9082 | 1,765,636 | 1,748,331 | `9abcb2b7d9fadd9da043a3af43e8ee569f7099d87d20daf39a69e7e1a76c5624` | `242e9ea4bcaffa93e3b3e23bd746b303b9ab39739cd754bd88ef8efd2bc56d95` |
| Validation | `data/vigoemotions/val.csv` | 2,066 | 2,066 | 3,958 | 3,958 | 0 | 1.9158 | 221,509 | 219,342 | `d3a473a65bf10d3d07423306a4324e94c9979d42d58f6a05cceb4cc1cc4fcab0` | `740bea175b72c7c9e38bc50089065b83dfa72bc55d39cd4b4d06cbd1b720ab08` |
| Test | `data/vigoemotions/test.csv` | 2,067 | 2,067 | 3,942 | 3,942 | 0 | 1.9071 | 229,134 | 226,981 | `0f5fab6cbb2d02545d074dbd01bb6e3f24b2007ea9f3192305a029b5e17f654a` | `e96818d9e3ab134d3c72d1e629c072a9ea0bbe4d86d932427141531df003479a` |
| **Total** | — | **20,664** | **20,664** | **39,445** | **39,445** | **0** | **1.9089** | — | — | — | — |

### Cross-Split Leakage & Line-Ending Hash Verification
- **ID Overlap:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- **Missing / Empty Values:** `0` empty `id`, `0` empty `text`, `0` empty `labels`.
- **Line-Ending Provenance Proof:** Local Windows CSV files carry CRLF (`\r\n`) endings (`SHA256`: train `d8c5302b...`, val `7a2da636...`, test `fa329b61...`). Replacing `\r\n -> \n` yields **exact byte-for-byte identity** with the Kaggle Linux `dataset_hashes` recorded in `outputs/c3_clean_ensemble/c3_clean_artifacts/environment.json` and `outputs/final_evaluation/c3_clean_artifacts/environment.json`.

### Historical Duplicate-Label Defect (Resolved at Commit `2ee0104`)
- Prior to commit `2ee0104` (2026-07-20, `fix: duplicated label id in test.csv`), row 1665 (`id = you002641`) contained `labels = "[11, 8, 12, 9, 12]"` (one repeated label `12`), yielding `3,943` raw list entries vs. `3,942` multi-hot positives.
- Commit `2ee0104` removed the duplicate entry in `data/vigoemotions/test.csv` -> `"[11, 8, 12, 9]"`.
- Because `outputs/c3_clean/data_audit.json` and `outputs/c3_clean/final_discrepancy_report.md` were generated at commit `0dc62d4` (before `2ee0104`), those stale audit files falsely flag local `test.csv` as failing.
- By contrast, `data/vigoemotions_extended/test.csv` (229,138 bytes, `SHA256: a82cda5da58b6e20...`) **still retains** the pre-`2ee0104` duplicate label row (`raw_entries = 3,943`, `dup_lbl_rows = 1`).

---

## 2. Canonical 28-Label Vocabulary and Per-Split Supports

Verified identical across `docs/label_dict.json`, `data/docs/label_dict.json`, `data/vigoemotions_extended/label_dict.json`, `src/utils.py::EMOTION_LABELS`, `src/c3_clean/data_audit.py::LABEL_NAMES`, and `scripts/run_decisive_ablations.py::EMOTION_LABELS`:

| ID | Label | Train | Val | Test | All | ID | Label | Train | Val | Test | All |
|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | `amusement` | 2,868 | 327 | 374 | 3,569 | 14 | `curiosity` | 840 | 112 | 100 | 1,052 |
| 1 | `excitement` | 824 | 91 | 98 | 1,013 | 15 | `confusion` | 676 | 89 | 84 | 849 |
| 2 | `joy` | 1,614 | 168 | 204 | 1,986 | 16 | `fear` | 745 | 117 | 98 | 960 |
| 3 | `love` | 1,175 | 148 | 143 | 1,466 | 17 | `nervousness` | 728 | 109 | 96 | 933 |
| 4 | `desire` | 762 | 102 | 80 | 944 | 18 | `remorse` | 707 | 96 | 87 | 890 |
| 5 | `optimism` | 1,046 | 122 | 142 | 1,310 | 19 | `embarrassment` | 885 | 137 | 107 | 1,129 |
| 6 | `caring` | 1,062 | 131 | 150 | 1,343 | 20 | `disappointment` | 1,522 | 211 | 197 | 1,930 |
| 7 | `pride` | 774 | 87 | 86 | 947 | 21 | `sadness` | 2,785 | 354 | 345 | 3,484 |
| 8 | `admiration` | 883 | 107 | 101 | 1,091 | 22 | `grief` | 747 | 97 | 86 | 930 |
| 9 | `gratitude` | 765 | 96 | 108 | 969 | 23 | `disgust` | 1,206 | 164 | 141 | 1,511 |
| 10 | `relief` | 635 | 58 | 60 | 753 | 24 | `anger` | 1,589 | 185 | 189 | 1,963 |
| 11 | `approval` | 917 | 119 | 115 | 1,151 | 25 | `annoyance` | 2,662 | 331 | 343 | 3,336 |
| 12 | `realization` | 687 | 96 | 95 | 878 | 26 | `disapproval` | 969 | 123 | 112 | 1,204 |
| 13 | `surprise` | 651 | 87 | 85 | 823 | 27 | `neutral` | 821 | 94 | 116 | 1,031 |

---

## 3. Extended Dataset Audit (`data/vigoemotions_extended/`)

| File | Rows | Columns | `SHA256` (16 hex) | Findings |
|---|---|---|---|---|
| `train.csv` | 19,785 | `['id', 'text', 'labels']` | `54dbb4a6b8afdffc` | Contains all 16,531 canonical train IDs + 3,254 added rows; `0` overlap with `val.csv` or `test.csv`; `0` duplicate label rows. |
| `train - extended.csv` | 19,785 | `['id', 'text', 'labels']` | `54dbb4a6b8afdffc` | Byte-identical duplicate of `data/vigoemotions_extended/train.csv`. |
| `val.csv` | 2,066 | `['id', 'text', 'labels']` | `7a2da63676e4ba2c` | Byte-identical copy of canonical `data/vigoemotions/val.csv`. |
| `test.csv` | 2,067 | `['id', 'text', 'labels']` | `a82cda5da58b6e20` | Unpatched pre-`2ee0104` test split (`3,943` raw entries, `1` duplicate label row `you002641`). |
| `dataset_V1.xlsx` | — | — | `ccf357ee64cbf7e3` | Consensus-only workbook; contains no independent per-annotator decisions (Cohen's Kappa = `0.67` cannot be recomputed or verified from repository files). |

---

## 4. Text Preprocessing, Tokenization & Emoji2Vec Coverage Policies

1. **Emoji-to-Text Replacement Divergence**:
   - **Replaced (`emojis.json` -> Vietnamese words before ViSoBERT tokenization):** Used by 4A notebooks (`EmoViS_A0..A3`), `scripts/run_decisive_ablations.py` (`C0`, `C1`), and `scripts/strategy_b_campaign.py` (`B-C0`, `B-C1`, `B-A3`).
   - **Kept Raw Unicode:** Used by `src/preprocess.py`, `src/c3_clean/preprocessing.py`, and `C2` (`exp2_raw_emoji_no_branch`).
2. **Sequence Truncation & PyVi**:
   - `apply_pyvi=False` across all ViSoBERT configs (`src/train.py`, 4A notebooks, `c3_clean`, `run_decisive_ablations.py`, `strategy_b_campaign.py`), whereas the legacy Phase 1 `models/ViSoBERT.ipynb` called `pyvi.ViTokenizer.tokenize`.
   - `max_length` varies across lineages: `200` (`src/`), `160` (4A notebooks, `run_decisive_ablations.py`, `strategy_b_campaign.py`), and `128` (`src/c3_clean`). Per `outputs/c3_clean_ensemble/c3_clean_artifacts/preprocessing_audit.json`, test token length `p99 = 158.34` and `max = 292`, so `max_length=128` truncates >1% of test comments while `160` covers >99%.
3. **Emoji2Vec Binary & Extraction/Lookup Discrepancies**:
   - `data/emoji2vec.bin` (`SHA256: ca13da2b9a5329ee346d75f49a821e56c990373f637086a7e70cbc96c2fda11c`, 2,004,122 bytes) contains **1,661** vectors of dimension **300**.
   - Measured with `emoji==2.15.0` on raw `data/vigoemotions/{train,val,test}.csv`:

| Extraction & Lookup Policy | Implemented In | Train Emoji Comments | Val Emoji Comments | Test Emoji Comments | Test Occurrences | Test Covered in Emoji2Vec | OOV Handling & Zero-Gating |
|---|---|---|---|---|---|---|---|
| **Policy A**: `emoji.emoji_list` + exact then strip `\ufe0e`/`\ufe0f` | `src/c3_clean/preprocessing.py` | 4,109 (24.86%) | 508 (24.59%) | 536 (25.93%) | 976 | 785 (80.43%) | OOV zero included in mean; no zero-gate |
| **Policy B**: `emoji.emoji_list` + exact key lookup | 4A notebooks (`EmoViS_A2`, `EmoViS_A3`) | 4,109 (24.86%) | 508 (24.59%) | 536 (25.93%) | 976 | 784 (80.33%) | OOV zero included in mean (max 30 tokens); no zero-gate |
| **Policy C**: `[c for c in text if c in EMOJI_DATA]` + exact key lookup | `scripts/run_decisive_ablations.py`, `scripts/strategy_b_campaign.py` branch | 4,054 (24.52%) | 499 (24.15%) | 529 (25.59%) | 960 | 700 (72.92%) | OOV zero included in mean; no zero-gate |
| **Policy D**: `ch in EMOJI_DATA`, exclude OOV from mean + zero-gate | `src/model_emoji.py` (unused in 4A/c3_clean/decisive) | 4,054 (24.52%) | 499 (24.15%) | 529 (25.59%) | 960 | 700 (72.92%) | OOV excluded from mean; **zero-gate applied** |

*Note:* This explains the exact difference between the historical notebook counts (`4054 / 499 / 529` via `EMOJI_DATA` character scan) and the `c3_clean` / Strategy B `emoji.emoji_list` counts (`4109 / 508 / 536`, i.e., `25.93%` on test vs. `26.03%` reported in manuscript Table 1).

---

## 5. Prediction Array Integrity & Ground-Truth Alignment

All `.npy` arrays outside `epochs/` in `outputs/` were verified for shape, dtype, finite probability range `[0.0, 1.0]`, and element-wise equality against canonical `data/vigoemotions/val.csv` (`2066 x 28`) and `data/vigoemotions/test.csv` (`2067 x 28`) target matrices:

| Artifact Group | Probability Arrays Verified | Target Matrix Equality (`np.array_equal`) | Explicit Sample IDs Stored? | Findings |
|---|---|---|---|---|
| `outputs/A0_Baseline`, `A1_ASL`, `A2_EmoViS`, `A3_CB` (12 seeds) | `val_probs.npy` `(2066, 28)`, `test_probs.npy` `(2067, 28)` (`float32`, finite in `[0,1]`) | **PASS** (`True` for all 12 val and 12 test `int8` target arrays) | No separate `val_ids`/`test_ids` file | Targets match canonical CSV order row-for-row. |
| `outputs/c3_clean_ensemble/c3_clean_artifacts` (3 seeds + ensemble) | `val_probs.npy`, `test_probs.npy` (`float32`/`float64`, finite in `[0,1]`) | **PASS** (`True` for all `int64` target arrays) | `val_ids.json`/`test_ids.json` reconstructed by `c3_clean` from raw CSV | Original Kaggle `vigoemo-artifacts` bundle lacked explicit IDs, verified via row-wise target matrix match. |
| `outputs/final_evaluation/c3_clean_artifacts/experiments` (15 seeds) | `val_probs.npy`, `test_probs.npy` (`float32`, finite in `[0,1]`) | **PASS** (`True` for all 15 seed target arrays) | Yes (`val_ids.json`, `test_ids.json` match canonical ID order) | Shapes, IDs, and targets valid; metrics reflect underfit `lr=2e-5` runs. |
| `outputs/C3_Backbone/C3_Backbone`, `C4_Losses`, `C6a_MulSupCon` (12 runs) | `test_probs.npy` `(2067, 28)` (no `val_probs.npy`) | **PASS** (`True` for all 12 `labels_test.npy` arrays) | No | Single-seed test predictions only; `Loss_ASL_Reference__seed42` is a byte-identical copy of `4A A2_EmoViS seed42`. |
| `outputs/C3_Backbone/Gemini_35_flash_lite` | `test_probs.npy` `(100, 28)` | **FAIL** (`test_targets.npy` does NOT match first 100 canonical test rows) | No (`llm_predictions.csv` has `text`, `true_labels`, `gemini_output`) | Rate-limited 100-row LLM run; `MF1-0.5 = 0.0038`; marked `MISMATCHED`. |
| `outputs/c3_clean/predictions/` (28 `.npy` files) | 27 `test_probs.npy` `(2067, 28)` + `test_labels.npy` `(2067, 28)`; **0 `val_probs.npy`** | `test_labels.npy` == canonical `test.csv` | No | **HIGH RISK**: Mixes 3 incompatible experiment families without `val_probs.npy` or `thresholds.json`. |
