# 03 — Canonical Results, CLI Evaluation, Subgroup & Historical Verification

**Audit Date:** 2026-12-06  
**Scope:** Independent verification of Tasks C, D, E, and F across the 12 canonical runs (`C0`, `C1`, `F7`, `F8`), emoji coverage/subgroups, statistical protocol, and historical baselines.

---

## 1. Reproducibility Scope Boundary (Honest Classification)

Because neither the merged repository (`a56eacb`) nor `EmoViS_R3_handoff_submit.zip` contains the 12 raw prediction `.npy` bundles (`probs_val.npy`, `probs_test.npy`) or `.pt` checkpoints for `C0`, `C1`, `F7`, and `F8`, independent verification on this workstation separates strictly into four tiers:

| Reproducibility Level | `C0`/`C1` (`p02_rerun_20261127`) | `F7`/`F8` (`R3-F{7,8}-S{42,1,7}-A01`) | Historical C3 & 4A-A3 (`artifacts/`) |
|---|---|---|---|
| **Dataset, label order, emoji coverage & subgroup mask hashes** | **VERIFIED LOCALLY** (direct CLI on `data/vigoemotions/`) | **VERIFIED LOCALLY** | **VERIFIED LOCALLY** |
| **Manifest, arithmetic, Holm-Bonferroni, CB weight & code-hash checks** | **VERIFIED LOCALLY** (`0.0` / `<1.6e-16` error) | **VERIFIED LOCALLY** | **VERIFIED LOCALLY** |
| **Raw prediction-array replay (`.npy` -> thresholds -> test metrics -> bootstrap)** | **BLOCKED LOCALLY** (`.npy` bundles external; verified on R3 workstation per `output_verification.json`) | **BLOCKED LOCALLY** (`.npy` bundles external; verified on R3 workstation per `output_verification.json`) | **VERIFIED LOCALLY** via `scripts/emovis_cli.py compute-metrics` |
| **Checkpoint-level `.pt` inspection** | **UNAVAILABLE** (absent from R1 delivery even to R3) | **EXTERNAL** (verified on R3 workstation, absent locally) | **VERIFIED LOCALLY** (4A-A3 `.pt` present; C3 `.pt` absent) |
| **Training-level reproduction (GPU re-execution)** | **NOT EXECUTED** (out of audit scope; 3 R1 wrapper scripts absent) | **NOT EXECUTED** (out of audit scope; training code hashes verified) | **UNRESOLVED** (original C3 recipe incomplete) |

---

## 2. Canonical 12-Run Provenance & Seed-42 Reconciliation Audit (Task C)

All 12 runs in `reports/reviewer03/evidence/four_cell/input_audit.json` (December 2 canonical package) share base commit `8cab79a1d673aa075c9d575180a3192e4c5705da`, pinned `uitnlp/visobert` revision `196a62afad9cbe4f52a54aabad828b13f0eec59a`, slow tokenizer (`use_fast=False`), `max_length=160`, `masked_mean` pooling, `Linear(300,768)->GELU->LayerNorm` projection when branch is on, codepoint emoji extraction (`char_emoji_data`, `emoji==2.15.0`), OOV zero inclusion in mean, `val_macro_f1_fixed_0_5` checkpoint selection, and canonical ViGoEmotions splits (`16,531` / `2,066` / `2,067`, 28 labels).

| Run ID | Cell | Seed | Campaign / Protocol | Best Epoch / Stop | Test MF1-opt | Test MF1@0.5 | Test Micro-F1 | Test mAP | Checkpoint Status | Audit Classification |
|---|---|---:|---|---|---:|---:|---:|---:|---|---|
| `R1V2-p02-rerun-20261127-C0-s42` | C0 | 42 | `p02-rerun-20261127` | 12 / max_epochs | 0.623230 | 0.623046 | 0.635954 | 0.654041 | Hash + receipt only (binary absent) | **PARTIALLY_VERIFIED** |
| `R1V2-p02-rerun-20261127-C0-s1` | C0 | 1 | `p02-rerun-20261127` | 8 / early_stopping | 0.616814 | 0.612070 | 0.630235 | 0.653140 | Hash + receipt only (binary absent) | **PARTIALLY_VERIFIED** |
| `R1V2-p02-rerun-20261127-C0-s7` | C0 | 7 | `p02-rerun-20261127` | 12 / max_epochs | 0.620892 | 0.619388 | 0.631264 | 0.648845 | Hash + receipt only (binary absent) | **PARTIALLY_VERIFIED** |
| `R1V2-p02-rerun-20261127-C1-s42` | C1 | 42 | `p02-rerun-20261127` | 12 / max_epochs | 0.617004 | 0.618988 | 0.630466 | 0.655903 | Hash + receipt only (binary absent) | **PARTIALLY_VERIFIED** |
| `R1V2-p02-rerun-20261127-C1-s1` | C1 | 1 | `p02-rerun-20261127` | 12 / max_epochs | 0.617862 | 0.613085 | 0.627718 | 0.655725 | Hash + receipt only (binary absent) | **PARTIALLY_VERIFIED** |
| `R1V2-p02-rerun-20261127-C1-s7` | C1 | 7 | `p02-rerun-20261127` | 12 / max_epochs | 0.623338 | 0.618087 | 0.634670 | 0.658685 | Hash + receipt only (binary absent) | **PARTIALLY_VERIFIED** |
| `R3-F7-S42-A01` | F7 | 42 | `r3_matched_section_6_4` | 4 / early_stop | 0.611560 | 0.589354 | 0.623176 | 0.654988 | Verified on R3 host (absent locally) | **PARTIALLY_VERIFIED** (external) |
| `R3-F7-S1-A01` | F7 | 1 | `r3_matched_section_6_4` | 5 / early_stop | 0.605190 | 0.591153 | 0.619006 | 0.638327 | Verified on R3 host (absent locally) | **PARTIALLY_VERIFIED** (external) |
| `R3-F7-S7-A01` | F7 | 7 | `r3_matched_section_6_4` | 7 / early_stop | 0.602420 | 0.595941 | 0.615657 | 0.643684 | Verified on R3 host (absent locally) | **PARTIALLY_VERIFIED** (external) |
| `R3-F8-S42-A01` | F8 | 42 | `r3_matched_section_6_4` | 5 / early_stop | 0.612027 | 0.599666 | 0.622476 | 0.641692 | Verified on R3 host (absent locally) | **PARTIALLY_VERIFIED** (external) |
| `R3-F8-S1-A01` | F8 | 1 | `r3_matched_section_6_4` | 6 / early_stop | 0.614542 | 0.601959 | 0.628188 | 0.648557 | Verified on R3 host (absent locally) | **PARTIALLY_VERIFIED** (external) |
| `R3-F8-S7-A01` | F8 | 7 | `r3_matched_section_6_4` | 5 / early_stop | 0.623250 | 0.599483 | 0.628895 | 0.647717 | Verified on R3 host (absent locally) | **PARTIALLY_VERIFIED** (external) |

**Seed-42 Campaign Verification:**
- In the **December 2 handoff**, all six `C0`/`C1` run IDs carry the unified prefix `R1V2-p02-rerun-20261127-` and shared `actual_contract_sha256 = a280f2a2222d2df3701475ce9d2e7b56bed84b9c15087faa18a297e45e7822c3` (`protocol_version = 2`).
- In the **merged repository (`a56eacb`)**, `reports/reviewer03/evidence/four_cell/` still embeds the superseded Nov 30 mixed run (`R1-C0-s42` / `R1-C1-s42` mixed with `p02-rerun-20261127` seeds 1 and 7).
- **Remaining C0/C1 Provenance Gaps (`input_audit.json` lines 504–523):** Six `.pt` checkpoints, three frozen R1 source scripts (`frozen_source/kaggle_runner.py`, `frozen_source/p02_logging.py`, `frozen_source/run_decisive_ablations.py`), `input_manifest.json`, and two logging-smoke files were absent from R1's delivery; therefore, independent reviewers cannot verify checkpoint weights or inspect R1's wrapper/logging code directly.

---

## 3. Reference vs. Independently Verified Metrics & Statistical Protocol (Task D)

### 3.1 Ensemble & Per-Seed Summary Verification

Independent arithmetic verification against `per_seed_results.csv`, `matched_results.csv`, and `manuscript_metrics.json` (December 2 canonical package):

| Cell | Objective | Branch | Recomputed Seed Mean ± Sample SD (`ddof=1`) | Max Abs Diff vs. Handoff | Ensemble MF1-opt | Ensemble MF1@0.5 | Ensemble Micro-F1 | Ensemble mAP | Merged Repo (`a56eacb`) Value |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **C0** | Weighted BCE | Off | `0.620312 ± 0.003247` | `0.0` | `0.628078` | `0.628553` | `0.639424` | `0.669025` | **STALE** (`0.627610` MF1-opt) |
| **C1** | Weighted BCE | On | `0.619401 ± 0.003436` | `0.0` | `0.626445` | `0.623953` | `0.640212` | `0.672642` | **STALE** (`0.623824` MF1-opt) |
| **F7** | ASL + CB | Off | `0.606390 ± 0.004687` | `0.0` | `0.624817` | `0.617481` | `0.640157` | `0.672677` | Matches (`0.624817`) |
| **F8** | ASL + CB | On | `0.616606 ± 0.005890` | `0.0` | `0.627096` | `0.616777` | `0.637159` | `0.666806` | Matches (`0.627096`) |

### 3.2 Four Primary Paired Contrasts & Holm-Bonferroni Verification

Code inspection of `scripts/r3_evaluate.py` (lines 275–332) confirms exact agreement with the manuscript's statistical specification:
- **Resampling:** `10,000` paired test-row draws (`N = 2,067`) using `numpy.random.default_rng(42)` (PCG64), sampling rows uniformly with replacement and preserving all 28 labels per comment together.
- **Confidence interval:** `np.quantile(result, (0.025, 0.975), axis=0)` (marginal 95% percentile interval conditional on fitted ensembles and frozen validation thresholds).
- **Centered two-sided p-value:** `(1 + np.sum(np.abs(result - observed) >= np.abs(observed), axis=0)) / (draws + 1)`.
- **Holm-Bonferroni step-down:** Independently recomputed via `emovis_cli.holm_bonferroni` across all 4 raw p-values (`0.0` absolute error):

| Contrast | Metric | Recomputed Point Delta | Handoff 95% CI | Raw Two-Sided p | Recomputed Holm p | Abs Diff vs. Handoff | Merged Repo (`a56eacb`) Holm p |
|---|---|---:|---|---:|---:|---:|---:|
| `C1-C0` | `mf1_opt` | `-0.001633` (`-0.00163259`) | `[-0.009404, +0.006138]` | `0.682332` | `1.000000` | `0.0` | **STALE** (`0.637736`) |
| `C1-C0` | `map` | `+0.003617` (`+0.00361703`) | `[-0.001464, +0.008560]` | `0.155984` | `0.467953` | `0.0` | **STALE** (`0.421158`) |
| `F8-F7` | `mf1_opt` | `+0.002279` (`+0.00227873`) | `[-0.006520, +0.011280]` | `0.622338` | `1.000000` | `0.0` | **STALE** (`0.637736`) |
| `F8-F7` | `map` | `-0.005871` (`-0.00587089`) | `[-0.011717, +0.000194]` | `0.052795` | `0.211179` | `0.0` | Matches (`0.211179`) |

*Note on raw bootstrap draw replay:* Re-running `r3_evaluate.py` / `r3_four_cell.py` from raw test probabilities to reproduce the 10,000 draws locally requires the external `.npy` prediction bundles (currently absent).

### 3.3 CB Positive-Term Weights Verification

Independently computed from `data/vigoemotions/train.csv` (`N = 16,531`, `beta = 0.999`, normalized to unit mean across 28 labels):
- `min = 0.638296` (`amusement`), `max = 1.280398` (`relief`), `mean = 1.000000`, `max/min = 2.005962`. Matches revised `main.tex` line 131 (`0.6383 to 1.2804`) and `loss_semantics_audit.md` exactly.

---

## 4. Emoji Coverage & Subgroup Verification (Task E)

Independently executed via `scripts/emovis_cli.py validate-data` and direct Python verification on `data/vigoemotions/test.csv` + `data/emoji2vec.bin` (`emoji==2.15.0`):

| Metric | Reference Claim | Independently Recomputed | Status |
|---|---|---|---|
| `data/emoji2vec.bin` asset | `1,661` entries, `300`-d | `1,661 x 300`, SHA-256 `ca13da2b9a5329ee346d75f49a821e56c990373f637086a7e70cbc96c2fda11c` | **VERIFIED** |
| Codepoint detector (`ch in emoji.EMOJI_DATA`) | `529 / 2,067` (`25.59%`) | `529 / 2,067` (`25.5926%`) | **VERIFIED** |
| Codepoint Emoji2Vec occurrence coverage | `700 / 960` (`72.92%`) | `700 / 960` (`72.9167%`) | **VERIFIED** |
| Unicode-sequence detector (`emoji.emoji_list`) | `536 / 2,067` (`25.93%`) | `536 / 2,067` (`25.9313%`), `976` occurrences (`784` exact, `785` VS-stripped) | **VERIFIED** |
| Non-emoji subgroup (`~emoji_list`) | `1,531 / 2,067` | `1,531 / 2,067` (`74.0687%`) | **VERIFIED** |
| Exact `bool` `.npy` mask SHA-256 (`emoji_present_unicode`) | `bd31ec0d...ef3a707` | `bd31ec0d92ad1c0ca0ae64ed9dcdb9534a250522806ae8a5e018a2a93ef3a707` | **EXACT MATCH** |
| Exact `bool` `.npy` mask SHA-256 (`emoji_absent_unicode`) | `fe8fd70c...0e6e5fd0` | `fe8fd70c26965c1a2d2c7d051f9b4614dd340c0e2f9cb42df7bc4e1c0e6e5fd0` | **EXACT MATCH** |
| All 28 per-label supports in both subgroups | Recorded in `p04_verification.json` | Exact match across all `28 + 28` label counts (`min` in emoji-present: `8` for `curiosity` and `neutral`; `min` in emoji-absent: `38` for `relief`) | **EXACT MATCH** |

The **7 test comments** detected by `emoji.emoji_list` (`536`) but missed by codepoint membership (`529`) are: `tik023628`, `tik023395`, `tik024147`, `tik023497`, `tik023746`, `tik023466`, and `tik023874`.

### Subgroup Contrast Audit (`subgroup_results.csv` & `scripts/r3_verify_p04.py`)

Code audit of `scripts/r3_verify_p04.py` (lines 65–138) confirms:
- Thresholds are frozen from each model's full-validation ensemble (zero test-subset threshold refitting).
- Subgroup bootstrap uses `10,000` paired subgroup-row resamples with `numpy.random.RandomState(42)` (distinct from the full-test `default_rng(42)` convention) and reports unadjusted exploratory raw p-values.
- All four reported point differences match `treatment_macro_f1 - baseline_macro_f1` to `< 8e-17`:
  - `Emoji-present (536)` `C1-C0`: `0.624610 - 0.613454 = +0.011156`, 95% CI `[-0.009966, +0.031717]`, raw `p = 0.288771`.
  - `Emoji-absent (1,531)` `C1-C0`: `0.619426 - 0.622897 = -0.003471`, 95% CI `[-0.012513, +0.005473]`, raw `p = 0.445055`.
  - `Emoji-present (536)` `F8-F7`: `0.611569 - 0.605972 = +0.005598`, 95% CI `[-0.011816, +0.022484]`, raw `p = 0.530147`.
  - `Emoji-absent (1,531)` `F8-F7`: `0.622083 - 0.620675 = +0.001408`, 95% CI `[-0.009537, +0.012606]`, raw `p = 0.797720`.
- Raw `.npy` replay of these 4 subgroup contrasts remains blocked locally until the C0/C1/F7/F8 prediction bundles are available on disk.

---

## 5. Historical Result Reconciliation (Task F)

### 5.1 Historical C3 vs. 4A-A3 vs. Original Submitted Row

Independently recomputed via `scripts/emovis_cli.py compute-metrics`:

| Source | MF1-opt | MF1@0.5 | Micro-F1 (tuned) | mAP | Provenance Status |
|---|---:|---:|---:|---:|---|
| Archived Historical C3 (`artifacts/historical/c3_historical_ensemble_06329/ensemble/`) | **0.632941** | **0.630884** | **0.648576** | **0.687815** | **VERIFIED** (saved arrays, no `.pt` locally) |
| Archived 4A-A3 (`artifacts/verified/4a_A3_emovis_mean_asl_cb/ensemble/`) | **0.636837** | **0.610466** | **0.651855** | **0.687507** | **VERIFIED** (saved `.pt` + `.npy` + IDs) |
| Original submitted manuscript Table 4 (`../AMI2026/main.tex` line 203) | `0.6329` | `0.6214` | `0.6550` | `0.6875` | **MISMATCHED** (`0.6329` from C3, `0.6875` from 4A-A3; `0.6214` & `0.6550` unresolved) |

The revised manuscript (`main.tex` line 249) accurately reports the four recalculated C3 values (`0.6329`, `0.6309`, `0.6486`, `0.6878`) and discloses that `0.6875` matches 4A-A3 while `0.6214` and `0.6550` remain unresolved.

### 5.2 Other Historical Findings & Disposition Recommendations

1. **Historical Single-Seed Loss Comparison (`Table 7`) — CRITICAL BUG FOUND:**
   - Direct inspection of `artifacts/historical/auxiliary_single_seed/c4_losses/C4_summary.csv` and independent computation of `MF1@0.5` on `test_probs.npy` proves that **Column 2 (`0.6305`, `0.6435`, ..., `0.6369`) is Validation tuned MF1 (`Val MF1`)** and **Column 3 (`0.6096`, `0.6168`, ..., `0.6165`) is Test tuned MF1 (`Test MF1`)**, NOT Test `MF1-opt` and Test `MF1-0.5`!
   - Recomputed actual `Test MF1@0.5` values from `test_probs.npy` are: `BCE = 0.6084`, `WeightedBCE = 0.6151`, `FocalLoss = 0.5893`, `LDAM = 0.6006`, `DBLoss = 0.5784`, `ZLPR = 0.6179`.
   - Furthermore, `ASL_Reference` (`Val MF1 = 0.636941`, `Test MF1 = 0.616455`) is literally `4a_A2_emovis_mean_asl` seed 42 (`summary_seeds.csv`).
   - **Disposition:** Must fix column labels (`Val MF1-opt` and `Test MF1-opt`) or move to supplementary material after correcting the header error.
2. **Historical `MulSupCon` (`Section 6.4`):**
   - Direct evaluation of `artifacts/historical/auxiliary_single_seed/c6a_mulsupcon/MulSupCon__seed42/test_probs.npy` gives `MF1@0.5 = 0.570756` (`0.5708`), `mAP = 0.650616` (and no `val_probs.npy` exists). The manuscript implies tuned Macro-F1 alongside `0.6236`. **Disposition:** Clarify metric cutoff (`MF1@0.5`) or move exploratory regularizers to supplementary material.
3. **Historical `A0–A3` Sequential Ablation (`Table 6`):**
   - `A0` seed scores printed as `0.6133 / 0.6231 / 0.6155` trace to stale `multi_seed_results.csv`, whereas verified 4A-A0 `metrics.json` / validation refits give `0.6134 / 0.6215 / 0.6138`. **Disposition:** Move to supplementary or footnote the exact discrepancy; keep out of primary attribution conclusions.
4. **Historical `C0–C2` Weighted-BCE Study (`0.6297` / `0.6298` / `0.6274`):**
   - Remote on Kaggle (`nhatphatnguyen/emovis-decisive`, absent locally). **Disposition:** Retain briefly as historical context for raw-Unicode `C2` only (clearly marked non-reproduced locally).
5. **Historical Per-Class `A0 vs. C3` (`Table 8`) & TACO Diagnostic (`Section 6.4`):**
   - Table 8 spans multi-factor execution changes (cannot isolate emoji fusion); TACO (`15.28%` cluster-negative overlap) has unresolved pairing-bug provenance and `taco_cosine_stats.json` points to `A2_controlled_ASL_Emoji` seed 42. **Disposition:** Move Table 8 and TACO diagnostic to supplementary material (or keep strictly caveated and excluded from main claims).

---

## 6. Executed CLI Commands & Observed Results

```powershell
# 1. Canonical dataset & Emoji2Vec verification (PASSED)
python scripts/emovis_cli.py validate-data --data-dir data/vigoemotions --docs-dir docs --emoji2vec-path data/emoji2vec.bin --output-dir <scratch>/validate_data --overwrite
# Output: Data validation PASSED for data\vigoemotions

# 2. Historical C3 ensemble recomputation (PASSED)
python scripts/emovis_cli.py compute-metrics --val-probs artifacts/historical/c3_historical_ensemble_06329/ensemble/val_probs.npy --val-targets artifacts/historical/c3_historical_ensemble_06329/ensemble/val_targets.npy --test-probs artifacts/historical/c3_historical_ensemble_06329/ensemble/test_probs.npy --test-targets artifacts/historical/c3_historical_ensemble_06329/ensemble/test_targets.npy --data-dir data/vigoemotions --output-dir <scratch>/hist_c3 --overwrite
# Output: test MF1-opt=0.632941 | MF1-0.5=0.630884 | mAP=0.687815

# 3. Verified 4A-A3 ensemble recomputation (PASSED)
python scripts/emovis_cli.py compute-metrics --val-probs artifacts/verified/4a_A3_emovis_mean_asl_cb/ensemble/val_probs.npy --val-targets artifacts/verified/4a_A3_emovis_mean_asl_cb/ensemble/val_targets.npy --test-probs artifacts/verified/4a_A3_emovis_mean_asl_cb/ensemble/test_probs.npy --test-targets artifacts/verified/4a_A3_emovis_mean_asl_cb/ensemble/test_targets.npy --data-dir data/vigoemotions --output-dir <scratch>/4a_a3 --overwrite
# Output: test MF1-opt=0.636837 | MF1-0.5=0.610466 | mAP=0.687507

# 4. Full unit test suite on merged main (FAILED — 25/28 passed, 3 missing-fixture failures)
$env:USE_TF="0"; $env:TRANSFORMERS_NO_TF="1"; $env:CUDA_VISIBLE_DEVICES=""
python -m unittest discover -s tests -p "test_*.py" -v
# Output: Ran 28 tests in 11.832s — FAILED (failures=1, errors=2)
```
