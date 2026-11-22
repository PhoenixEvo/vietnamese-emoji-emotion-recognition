# Phase D — Metric Reproduction and Consistency Audit

**Audit Date:** 2026-11-22  
**Verification Method:** Independent pure-NumPy recomputation against canonical `val.csv` (`2,066 x 28`) and `test.csv` (`2,067 x 28`) ground truth.

---

## 1. Audited Metric & Statistical Definitions

1. **Macro-F1 / Micro-F1 / Weighted-F1:** Computed across all 28 classes with `zero_division=0` (classes with `2*TP + FP + FN == 0` contribute `0.0` to the 28-class Macro average).
2. **Validation-Only Per-Class Threshold Optimization (`opt_thresh`):**
   - Verified in `notebooks/EmoViS_A0..A3.ipynb`, `src/c3_clean/evaluation.py::fit_per_class_thresholds`, and `scripts/run_decisive_ablations.py::optimize_per_class_thresholds`.
   - Grid: `np.arange(0.05, 0.95, 0.01)` (`0.05` to `0.94` inclusive).
   - Strict improvement update (`score > best_f1`), fallback to `0.5` if validation class positive support `< 10`, clipped to `[0.15, 0.85]`.
   - For all 30 local seed bundles across 4A, Historical C3, and FinalEval, recomputing thresholds from `val_probs.npy` + `val_targets.npy` matches saved `thresholds.json` to `max_abs_diff = 0.00e+00`.
3. **Ensemble Construction:** Arithmetic mean of `val_probs` across seeds `[42, 1, 7]` and arithmetic mean of `test_probs` across seeds `[42, 1, 7]`. Ensemble thresholds are fit freshly on the averaged validation probabilities (`val_probs`) and never on test probabilities.
4. **Mean Average Precision (`mAP`):** Unweighted arithmetic mean of per-class Average Precision (`average_precision_score`) over all 28 classes; threshold-independent.
5. **Paired Bootstrap Implementations Found in Repo (Differing Conventions):**
   - `scripts/run_decisive_ablations.py`: One-sided (`mean(draws <= 0)`), `np.random.RandomState(42)`, `B=10,000`.
   - `src/c3_clean/statistics.py`: Two-sided `2 * min((cnt(<=0)+1)/(B+1), (cnt(>=0)+1)/(B+1))`, `np.random.default_rng(42)`, `B=10,000`, plus per-class exact McNemar binomial tests with Holm-Bonferroni correction across 28 labels.
   - `scripts/strategy_b_campaign.py`: Two-sided centered `(1 + count(|draws - delta| >= |delta|)) / (B + 1)`, `np.random.default_rng(42)`, `B=10,000`, with Holm-Bonferroni across 4 predeclared family comparisons.

---

## 2. Independent Recomputation Results

### 2.1 Historical C3 Ensemble (`outputs/c3_clean_ensemble/c3_clean_artifacts/`)

| Run | Saved `MF1-opt` | Recomputed `MF1-opt` | Saved `MF1-0.5` | Recomputed `MF1-0.5` | Micro-F1 (opt) | Weighted-F1 (opt) | Recomputed `mAP` | Match Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Seed 42 | 0.631629 | 0.631629 | 0.620406 | 0.620406 | 0.641724 | 0.647817 | 0.680677 | **EXACT MATCH** |
| Seed 1 | 0.622466 | 0.622466 | 0.620909 | 0.620909 | 0.640440 | 0.640878 | 0.680435 | **EXACT MATCH** |
| Seed 7 | 0.631869 | 0.631869 | 0.627064 | 0.627064 | 0.645169 | 0.648824 | 0.682571 | **EXACT MATCH** |
| **3-Seed Mean ± Std (`ddof=1`)** | 0.628655 ± 0.005361 | 0.628655 ± 0.005361 | 0.622793 ± 0.003707 | 0.622793 ± 0.003707 | — | — | 0.681228 ± 0.001169 | **EXACT MATCH** |
| **3-Seed Prob Ensemble** | **0.632941** | **0.632941** | **0.630884** | **0.630884** | **0.648576** | **0.649630** | **0.687815** | **EXACT MATCH** |

### 2.2 4A Ablation Notebooks (`outputs/A0_Baseline`, `A1_ASL`, `A2_EmoViS`, `A3_CB`)

| System & Run | Saved `metrics.json` (`MF1-opt`) | `c3_clean/multi_seed_results.csv` | Recomputed `MF1-opt` | Recomputed `MF1-0.5` | Micro-F1 (opt) | Weighted-F1 (opt) | Recomputed `mAP` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4A_A0_Baseline_Clean` s42 | 0.613445 | 0.613272 | 0.613445 | 0.607443 | 0.627227 | 0.631682 | 0.655405 | Matches `metrics.json`; `multi_seed_results.csv` differs by `-0.000173` |
| `4A_A0_Baseline_Clean` s1 | 0.621527 | 0.623089 | 0.621527 | 0.618153 | 0.633979 | 0.639573 | 0.653273 | Matches `metrics.json`; `multi_seed_results.csv` differs by `+0.001562` |
| `4A_A0_Baseline_Clean` s7 | 0.613755 | 0.615477 | 0.613755 | 0.618483 | 0.633453 | 0.632347 | 0.651324 | Matches `metrics.json`; `multi_seed_results.csv` differs by `+0.001722` |
| **`4A_A0` Mean ± Std** | 0.616242 ± 0.004579 | 0.617279 ± 0.005150 | 0.616242 ± 0.004579 | 0.614693 ± 0.006281 | — | — | 0.653334 ± 0.002042 | **Discrepancy noted below** |
| **`4A_A0` 3-Seed Ensemble** | — | — | **0.628027** | **0.624193** | **0.642460** | **0.646360** | **0.670846** | Newly recomputed |
| `4A_A1_ASL` s42 / s1 / s7 | 0.607001 / 0.612804 / 0.614741 | Same | 0.607001 / 0.612804 / 0.614741 | 0.567441 / 0.579570 / 0.575906 | 0.6231 / 0.6230 / 0.6286 | 0.6265 / 0.6311 / 0.6321 | 0.6560 / 0.6579 / 0.6612 | **EXACT MATCH** |
| **`4A_A1` Mean ± Std** | 0.611515 ± 0.004028 | Same | 0.611515 ± 0.004028 | 0.574306 ± 0.006221 | — | — | 0.658374 ± 0.002666 | **EXACT MATCH** |
| **`4A_A1` 3-Seed Ensemble** | — | — | **0.628802** | **0.599476** | **0.643982** | **0.647123** | **0.681764** | Newly recomputed |
| `4A_A2_EmoViS` s42 / s1 / s7 | 0.616455 / 0.612620 / 0.612234 | Same | 0.616455 / 0.612620 / 0.612234 | 0.587185 / 0.585528 / 0.587261 | 0.6307 / 0.6271 / 0.6298 | 0.6341 / 0.6310 / 0.6334 | 0.6625 / 0.6632 / 0.6592 | **EXACT MATCH** |
| **`4A_A2` Mean ± Std** | 0.613770 ± 0.002334 | Same | 0.613770 ± 0.002334 | 0.586658 ± 0.000979 | — | — | 0.661626 ± 0.002125 | **EXACT MATCH** |
| **`4A_A2` 3-Seed Ensemble** | — | — | **0.635711** | **0.608981** | **0.652280** | **0.654508** | **0.687371** | Newly recomputed |
| `4A_A3_EmoViS_CB` s42 / s1 / s7 | 0.619027 / 0.618778 / 0.622439 | Same | 0.619027 / 0.618778 / 0.622439 | 0.585349 / 0.586609 / 0.585119 | 0.6336 / 0.6342 / 0.6332 | 0.6383 / 0.6381 / 0.6394 | 0.6625 / 0.6626 / 0.6603 | **EXACT MATCH** |
| **`4A_A3_CB` Mean ± Std** | 0.620081 ± 0.002045 | Same | 0.620081 ± 0.002045 | 0.585692 ± 0.000802 | — | — | 0.661811 ± 0.001288 | **EXACT MATCH** |
| **`4A_A3_CB` 3-Seed Ensemble** | — | — | **0.636837** | **0.610466** | **0.651855** | **0.654170** | **0.687507** | Newly recomputed |

### 2.3 Superseded `FinalEval` Runs (`outputs/final_evaluation/c3_clean_artifacts/experiments/`)

| Experiment | Saved Mean ± Std (`MF1-opt`) | Recomputed Mean ± Std (`MF1-opt`) | Recomputed Mean ± Std (`MF1-0.5`) | Ensemble `MF1-opt` | Ensemble `MF1-0.5` | Ensemble `mAP` |
|---|---:|---:|---:|---:|---:|---:|
| `A0_controlled_text_BCE` | 0.552265 ± 0.004238 | 0.552265 ± 0.004238 | 0.531005 ± 0.004618 | 0.558812 | 0.537815 | 0.591446 |
| `A1_controlled_text_ASL` | 0.555153 ± 0.002434 | 0.555153 ± 0.002434 | 0.521872 ± 0.004429 | 0.573970 | 0.546273 | 0.605685 |
| `A2_controlled_ASL_Emoji` | 0.559917 ± 0.003195 | 0.559917 ± 0.003195 | 0.520046 ± 0.002921 | 0.570968 | 0.538929 | 0.601897 |
| `A2_RDrop_03` | 0.502891 ± 0.003397 | 0.502891 ± 0.003397 | 0.447888 ± 0.005534 | 0.503916 | 0.448271 | 0.505730 |
| `A2_RDrop_10` | 0.293866 ± 0.020598 | 0.293866 ± 0.020598 | 0.151362 ± 0.013891 | 0.294405 | 0.148076 | 0.274357 |

### 2.4 Auxiliary Single-Seed (`seed=42`, No `val_probs.npy`) & Legacy CSV-Only Reports

- **`C3_Backbone` (recomputed at fixed `0.5` / `mAP` from `test_probs.npy`; `summary.csv` reported val-tuned MF1 without saving `val_probs.npy`):**
  - `vinai/phobert-base`: saved tuned `0.607596` | recomputed `MF1-0.5 = 0.557798`, `mAP = 0.642449`
  - `vinai/phobert-large`: saved tuned `0.603344` | recomputed `MF1-0.5 = 0.574386`, `mAP = 0.637589`
  - `xlm-roberta-base`: saved tuned `0.599804` | recomputed `MF1-0.5 = 0.569738`, `mAP = 0.643439`
  - `Fsoft-AIC/videberta-base`: saved tuned `0.454418` | recomputed `MF1-0.5 = 0.404400`, `mAP = 0.441699`
  - `Gemini_35_flash_lite` (100 rows only, mismatched targets): recomputed `MF1-0.5 = 0.003799`
- **`C4_Losses` (recomputed `MF1-0.5` / `mAP`; `summary.csv` reported val-tuned MF1):**
  - `BCE`: `0.609649` (saved tuned) | `MF1-0.5 = 0.608361`, `mAP = 0.649182`
  - `WeightedBCE`: `0.616820` | `MF1-0.5 = 0.615061`, `mAP = 0.656704`
  - `FocalLoss`: `0.616507` | `MF1-0.5 = 0.589291`, `mAP = 0.659856`
  - `LDAM`: `0.614745` | `MF1-0.5 = 0.600597`, `mAP = 0.654222`
  - `DBLoss`: `0.613129` | `MF1-0.5 = 0.578438`, `mAP = 0.648139`
  - `ZLPR`: `0.614279` | `MF1-0.5 = 0.617946`, `mAP = 0.656406`
  - `Loss_ASL_Reference` (duplicate of `4A A2_EmoViS seed 42`): `0.616455` | `MF1-0.5 = 0.587185`, `mAP = 0.662462`
- **`C6a_MulSupCon`**: `MulSupCon__seed42`: `MF1-0.5 = 0.570756`, `mAP = 0.650616`
- **Legacy CSV-Only Reports (mean of 28 per-class F1 rows, all support=3,942):**
  - `c1-visobert_reproduce/baseline_classification_report.csv`: `0.614066`
  - `c2-visobert_extended/extended_classification_report.csv`: `0.611526`
  - `c3-asl_emojicb_original/ASL_RDrop_fixed_a1.0_classification_report.csv`: `0.629471`
  - `c4-asl_emojicb_rdrop_extended/c4_classification_report.csv`: `0.631445`
- **Controlled Decisive Ablations (`C0=0.6297`, `C1=0.6298`, `C2=0.6274`):** **CANNOT BE RECOMPUTED LOCALLY** (probability arrays reside only on Kaggle `nhatphatnguyen/emovis-decisive`).

---

## 3. Paired Bootstrap Results on Local Ensembles (`B=10,000`, `seed=42`)

Recomputed on validation-tuned predictions across the complete `2,067` test set:

| Comparison | `Delta (B - A)` | 95% Percentile CI | `p` (Two-Sided Centered) | `p` (One-Sided `<= 0`) | Interpretation |
|---|---:|---|---:|---:|---|
| `4A_A1_Ens` - `4A_A0_Ens` | +0.000775 | [-0.008968, +0.010385] | 0.8722 | 0.4381 | Not statistically significant |
| `4A_A2_Ens` - `4A_A1_Ens` | +0.006909 | [-0.001864, +0.015853] | 0.1308 | 0.0628 | Not statistically significant (also confounded with CLS->Mean) |
| `4A_A3_CB_Ens` - `4A_A2_Ens` | +0.001126 | [-0.005223, +0.007412] | 0.7314 | 0.3645 | Not statistically significant |
| `4A_A3_CB_Ens` - `4A_A0_Ens` | +0.008810 | [-0.000361, +0.017936] | 0.0608 | 0.0304 | Marginal two-sided (`p=0.0608`), one-sided `0.0304` (confounded CLS->Mean) |
| `Historical_C3_Ens` - `4A_A0_Ens` | +0.004915 | [-0.003790, +0.013753] | 0.2716 | 0.1327 | Not statistically significant |

---

## 4. Root Causes of Identified Numerical Discrepancies

1. **Manuscript `Macro-F1 = 0.6329` vs. `mAP = 0.6875` Cross-Ensemble Attribution Mix-Up:**
   - `Historical_C3_Ensemble` (`outputs/c3_clean_ensemble/`) yields `MF1-opt = 0.632941` (`0.6329`), `MF1-0.5 = 0.630884`, and **`mAP = 0.687815` (`0.6878`)**.
   - `outputs/c3_clean/predictions/ensemble_emoviscb_test_probs.npy` is NOT `Historical_C3_Ensemble`—it is the 4A `A3_EmoViS_CB` ensemble, which yields `MF1-opt = 0.636837`, `MF1-0.5 = 0.610466`, and **`mAP = 0.687507` (`0.6875`)**.
   - `notebooks/appendix/nb1_extended_metrics.ipynb` loaded `ensemble_emoviscb_test_probs.npy` as `"EmoViS-Ens"`, which produced `mAP = 0.6875` (and `MF1-0.5 = 0.6105`) from a different ensemble than the `0.6329` headline row.
2. **`outputs/c3_clean/bootstrap_results.csv` (`0.5853` vs `0.6105`):**
   - Evaluated paired bootstrap at **fixed threshold `0.5`** comparing single-seed 42 models (`A0=0.6074`, `A1=0.5674`, `A2=0.5872`, `A3=0.5853`) against the 4A `A3` ensemble at fixed `0.5` (`0.6105`), rather than validation-tuned 3-seed ensembles.
3. **`outputs/c3_clean/multi_seed_results.csv` vs. `outputs/A0_Baseline/artifacts/*/metrics.json`:**
   - `fixed_0.5` Macro-F1 matches identically (`0.607443`, `0.618153`, `0.618483`), and `test_probs.npy` SHA256 matches identically, yet `multi_seed_results.csv` reports `MF1-opt = 0.613272 / 0.623089 / 0.615477` (`0.6173 ± 0.0052`) whereas `outputs/A0_Baseline/` `thresholds.json` + `metrics.json` + `classification_report.csv` consistently produce `0.613445 / 0.621527 / 0.613755` (`0.6162 ± 0.0046`). The `multi_seed_results.csv` numbers likely came from a slightly earlier validation threshold snapshot on Kaggle before `A0_Baseline` was re-saved.
4. **Historical EmoViS (`0.6329`) vs. Controlled `C0`/`C1`/`C2` (`0.6297`/`0.6298`/`0.6274`):**
   - Distinct code versions (`4A`/`vigoemo-artifacts` val-tuned checkpoint selection + ASL+CB vs. `run_decisive_ablations.py` fixed-0.5 checkpoint selection + WBCE + `EMOJI_DATA` char extraction). Also `C0`/`C1`/`C2` are missing locally and therefore cannot be recomputed locally without fetching `nhatphatnguyen/emovis-decisive`.
