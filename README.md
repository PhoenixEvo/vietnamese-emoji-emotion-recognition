# EmoViS: Emoji-Augmented ViSoBERT for Fine-Grained Multi-Label Emotion Recognition in Vietnamese Social Media Text

Official code, configurations, dataset splits, and machine-readable verification artifacts for the paper:

> **EmoViS: Emoji-Augmented ViSoBERT for Fine-Grained Multi-Label Emotion Recognition in Vietnamese Social Media Text**
>
> Nhat-Phat Nguyen<sup>1</sup>, Tran-Tan-Phat Bui<sup>1</sup>, Gia-Han Huynh<sup>1</sup>, Van-Quy Hoang<sup>2,*</sup>, and Danh-Huong Bui<sup>3</sup>
>
> <sup>1</sup> Ho Chi Minh City University of Technology and Engineering, Ho Chi Minh City, Vietnam (`{23110053,23110052,23110019}@student.hcmute.edu.vn`)  
> <sup>2</sup> Faculty of Information Technology, Ho Chi Minh City University of Industry and Trade, Ho Chi Minh City, Vietnam (`quyhv@huit.edu.vn`, *Corresponding author)  
> <sup>3</sup> Ho Chi Minh City University of Technology, Ho Chi Minh City, Vietnam (`bd.huong@hutech.edu.vn`)

---

## Overview

Fine-grained multi-label emotion recognition on Vietnamese social-media text involves informal orthography, frequent emoji usage, and a long-tailed 28-label output space. When text normalization already converts emoji into textual descriptions, it remains an open empirical question whether an explicit external emoji representation provides additional predictive value.

**EmoViS** pairs a ViSoBERT encoder (`uitnlp/visobert`) over normalized Vietnamese text with a fixed 300-dimensional Emoji2Vec branch extracted from raw Unicode emoji prior to normalization. This repository implements a controlled four-configuration study on **ViGoEmotions** (20,664 comments; 28 labels: 27 emotions + neutral) crossing the explicit emoji branch (**Off** vs. **On**) with two multi-label training objectives (**Weighted BCE** and **ASL + Class-Balanced Reweighting**), using identical data splits, text preprocessing, three random seeds (`{42, 1, 7}`), validation-only threshold tuning, and paired comment-level statistical evaluation.

### Key Findings

- **Overall performance:** Three-seed probability ensembles reach **0.6248--0.6281 Macro-F1** on the 2,067-comment test set (compared to the published single-model ViSoBERT baseline of 0.6150).
- **Controlled branch effect:** Turning on the fixed Emoji2Vec branch shifts ensemble Macro-F1 from **0.6281 to 0.6264** under Weighted BCE and from **0.6248 to 0.6271** under ASL+CB. All four paired 95% bootstrap confidence intervals (Macro-F1 and macro mAP across both objectives) span zero, with no statistically significant difference after Holm--Bonferroni correction.
- **Emoji vocabulary coverage:** While 536 of 2,067 test comments (25.93%) contain Unicode emoji sequences and 529 (25.59%) trigger the single-codepoint extractor, only **424 comments (20.51%)** contain at least one in-vocabulary Emoji2Vec symbol (`700/960 = 72.92%` extracted occurrences), constraining the effective reach of the fixed lookup branch.

---

## Main Results

All values below are generated directly from the verified canonical evidence in [`reports/final_integration/canonical_manuscript_metrics.json`](reports/final_integration/canonical_manuscript_metrics.json).

### Test Performance on ViGoEmotions (`n = 2,067`)

| Model / Configuration | Objective | Emoji Branch | Single / 3-Seed MF1-opt | Ensemble MF1-opt | Ensemble MF1-0.5 | Ensemble Micro-F1 | Ensemble mAP | Config File |
|---|---|---|---:|---:|---:|---:|---:|---|
| XLM-R Base (published) | -- | -- | 0.5621 | -- | -- | -- | -- | -- |
| PhoBERT-base-v2 (published) | -- | -- | 0.5633 | -- | -- | -- | -- | -- |
| CafeBERT (published) | -- | -- | 0.6117 | -- | -- | -- | -- | -- |
| ViSoBERT (published best) | -- | -- | 0.6150 | -- | -- | -- | -- | -- |
| **WBCE-Off** (`C0`) | Weighted BCE | Off | **0.6203 +/- 0.0032** | **0.6281** | **0.6286** | 0.6394 | 0.6690 | `configs/canonical/c0_text_wbce.yaml` |
| **WBCE-On** (`C1`) | Weighted BCE | On | 0.6194 +/- 0.0034 | 0.6264 | 0.6240 | **0.6402** | 0.6726 | `configs/canonical/c1_emoji2vec_wbce.yaml` |
| **ASL+CB-Off** (`F7`) | ASL+CB | Off | 0.6064 +/- 0.0047 | 0.6248 | 0.6175 | 0.6402 | **0.6727** | `configs/canonical/f7_r3_matched.yaml` |
| **ASL+CB-On** (`F8`) | ASL+CB | On | 0.6166 +/- 0.0059 | 0.6271 | 0.6168 | 0.6372 | 0.6668 | `configs/canonical/f8_r3_matched.yaml` |

*Published baselines are single-model Macro-F1 scores from the ViGoEmotions benchmark paper (EACL 2026) under its emoji-preserving setup. Matched configurations report 3-seed mean +/- sample standard deviation (`n - 1` denominator) over seeds `{42, 1, 7}` and 3-seed probability-averaged ensembles with validation-only per-class threshold tuning.*

### Paired Statistical Contrasts (Full Test Set, 10,000 Bootstrap Resamples)

| Contrast | Metric | Difference (On - Off) | 95% Bootstrap CI | Raw *p* | Holm-Adjusted *p* |
|---|---|---:|---|---:|---:|
| WBCE-On - WBCE-Off (`C1 - C0`) | Macro-F1 (tuned) | -0.00163 | [-0.00940, +0.00614] | 0.6823 | 1.0000 |
| WBCE-On - WBCE-Off (`C1 - C0`) | Macro mAP | +0.00362 | [-0.00146, +0.00856] | 0.1560 | 0.4680 |
| ASL+CB-On - ASL+CB-Off (`F8 - F7`) | Macro-F1 (tuned) | +0.00228 | [-0.00652, +0.01128] | 0.6223 | 1.0000 |
| ASL+CB-On - ASL+CB-Off (`F8 - F7`) | Macro mAP | -0.00587 | [-0.01172, +0.00019] | 0.0528 | 0.2112 |

*Paired test-row bootstrap uses `numpy.random.default_rng(42)` with two-sided centered p-values and 4-hypothesis Holm--Bonferroni family-wise error control.*

### Exploratory Unicode-Emoji Subgroup Contrasts

Using full-validation-fitted ensemble thresholds without subset re-tuning (`n = 536` Unicode-emoji-present vs. `n = 1,531` emoji-absent test comments):

| Subgroup (`n`) | Contrast | Branch Off | Branch On | Difference | Raw *p* | 95% CI |
|---|---|---:|---:|---:|---:|---|
| Emoji-present (536) | WBCE-On - WBCE-Off | 0.6135 | 0.6246 | +0.01116 | 0.2888 | [-0.00997, +0.03172] |
| Emoji-absent (1,531) | WBCE-On - WBCE-Off | 0.6229 | 0.6194 | -0.00347 | 0.4451 | [-0.01251, +0.00547] |
| Emoji-present (536) | ASL+CB-On - ASL+CB-Off | 0.6060 | 0.6116 | +0.00560 | 0.5301 | [-0.01182, +0.02248] |
| Emoji-absent (1,531) | ASL+CB-On - ASL+CB-Off | 0.6207 | 0.6221 | +0.00141 | 0.7977 | [-0.00954, +0.01261] |

---

## Repository Structure

```text
vietnamese-emoji-emotion-recognition/
├── configs/
│   └── canonical/                  # Canonical YAML configs for all matched and supplementary runs
├── data/
│   ├── vigoemotions/               # Fixed 80/10/10 splits (train.csv: 16,531; val.csv: 2,066; test.csv: 2,067)
│   └── emoji2vec.bin               # Pretrained 300-dim Emoji2Vec binary embeddings
├── docs/
│   ├── emojis.json                 # Emoji-to-text mapping used by the normalization pipeline
│   ├── label_dict.json             # 28-label ViGoEmotions index-to-name mapping
│   ├── patterns.json               # Regex normalization patterns
│   └── teencode4.txt               # Vietnamese teencode normalization lexicon
├── src/                            # Core models, losses (WBCE, ASL+CB, etc.), preprocessing, and training utilities
├── scripts/
│   ├── emovis_cli.py               # Unified CLI for data validation, metrics, ensembling, stats, and WBCE training
│   ├── r3_train.py                 # Matched ASL+CB single-seed training script
│   ├── r3_four_cell.py             # Four-cell ensemble & paired bootstrap evaluation pipeline
│   └── render_manuscript_tables.py # Deterministic generator for canonical JSON metrics and LaTeX tables
├── reports/
│   ├── final_integration/          # Canonical single-source-of-truth metrics JSON and test logs
│   ├── repository_audit/           # Artifact registry and CLI verification logs
│   ├── reviewer01/                 # Matched WBCE per-seed configs, checkpoint manifest, and SHA-256 checksums
│   └── reviewer03/evidence/        # Matched four-cell evaluation CSV/JSON outputs and run provenance
├── artifacts/                      # Verified supplementary predictions and archived exploratory studies
├── tests/                          # Reproducibility, preprocessing, loss, and evaluation unit tests
└── requirements.txt                # Python dependencies
```

### Configuration Identifier Mapping

Internal run identifiers used in configs and JSON manifests map to the manuscript names as follows:

| Manuscript Name | Manifest ID | Canonical Config | Objective | Emoji Branch |
|---|---|---|---|---|
| `WBCE-Off` | `C0` | `configs/canonical/c0_text_wbce.yaml` | Weighted BCE | Off |
| `WBCE-On` | `C1` | `configs/canonical/c1_emoji2vec_wbce.yaml` | Weighted BCE | On |
| `ASL+CB-Off` | `F7` | `configs/canonical/f7_r3_matched.yaml` | ASL + CB (`gamma_pos=0, gamma_neg=4, clip=0.05, beta=0.999`) | Off |
| `ASL+CB-On` | `F8` | `configs/canonical/f8_r3_matched.yaml` | ASL + CB (`gamma_pos=0, gamma_neg=4, clip=0.05, beta=0.999`) | On |

---

## Installation

Python 3.10+ and PyTorch >= 2.2.0 are recommended. Exact emoji extraction behavior requires `emoji==2.15.0`.

```bash
git clone https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition.git
cd vietnamese-emoji-emotion-recognition
pip install -r requirements.txt
```

To reproduce exact ViSoBERT tokenization and model loading behavior, pin `transformers==4.52.4`.

---

## Reproducing Verification, Evaluation, and Training

### 1. Validate Data Splits, Checksums, and Emoji2Vec Coverage

```bash
python scripts/emovis_cli.py validate-data \
  --data-dir data/vigoemotions \
  --docs-dir docs \
  --emoji2vec-path data/emoji2vec.bin \
  --output-dir outputs/cli_validate_data \
  --overwrite
```

### 2. Run the Automated Verification Suite

```bash
USE_TF=0 TRANSFORMERS_NO_TF=1 python -m unittest discover -s tests -p "test_*.py" -v
```

On Windows PowerShell:

```powershell
$env:USE_TF='0'; $env:TRANSFORMERS_NO_TF='1'
python -u -m unittest discover -s tests -p "test_*.py" -v
```

*(Note: 1 staging test that checks a local off-repo Kaggle contract archive is skipped automatically when that archive is not present.)*

### 3. Compute Metrics, Build Ensembles, and Run Paired Bootstrap Tests

Given saved validation and test probability arrays (`val_probs.npy`, `test_probs.npy`) and targets:

```bash
# Fit validation-only per-class thresholds and compute test/subgroup metrics
python scripts/emovis_cli.py compute-metrics \
  --val-probs path/to/val_probs.npy \
  --val-targets path/to/val_targets.npy \
  --test-probs path/to/test_probs.npy \
  --test-targets path/to/test_targets.npy \
  --data-dir data/vigoemotions \
  --output-dir outputs/eval_run \
  --overwrite

# Construct a 3-seed probability ensemble
python scripts/emovis_cli.py build-ensemble \
  --seed-dirs path/to/seed_42 path/to/seed_1 path/to/seed_7 \
  --data-dir data/vigoemotions \
  --output-dir outputs/ensemble_run \
  --overwrite

# Paired comment-level bootstrap (10,000 draws, seed 42) and McNemar tests
python scripts/emovis_cli.py paired-stats \
  --baseline-dir outputs/ensemble_off \
  --treatment-dir outputs/ensemble_on \
  --data-dir data/vigoemotions \
  --iterations 10000 \
  --seed 42 \
  --output-dir outputs/paired_stats \
  --overwrite
```

### 4. Train Matched Models (GPU Recommended)

For Weighted BCE configurations (`WBCE-Off` / `WBCE-On`, seeds `42`, `1`, `7`):

```bash
python scripts/emovis_cli.py train \
  --config configs/canonical/c1_emoji2vec_wbce.yaml \
  --seed 42 \
  --data-dir data/vigoemotions \
  --docs-dir docs \
  --emoji2vec-path data/emoji2vec.bin \
  --output-dir outputs/wbce_on_s42
```

Add `--dry-run` to validate configuration, splits, and dependencies without starting GPU training.

For ASL+CB matched configurations (`ASL+CB-Off` / `ASL+CB-On`), use `scripts/r3_train.py` with `configs/canonical/f7_r3_matched.yaml` or `configs/canonical/f8_r3_matched.yaml` (`python scripts/r3_train.py --help` for full arguments).

### 5. Regenerate Canonical Metrics and LaTeX Tables

```bash
python scripts/render_manuscript_tables.py \
  --ssot-path reports/final_integration/canonical_manuscript_metrics.json \
  --tables-dir outputs/generated_tables
```

---

## Data and Checkpoint Availability

- **Dataset splits (`data/vigoemotions/`):** Fixed 80/10/10 train/validation/test splits (`16,531` / `2,066` / `2,067` comments) derived from ViGoEmotions are included for direct reproducibility.
- **Emoji2Vec embeddings (`data/emoji2vec.bin`):** Included directly in the repository (originally released by Eisner et al., SocialNLP 2016).
- **Pretrained backbone:** `uitnlp/visobert` is downloaded automatically via Hugging Face Transformers.
- **Model checkpoints:** Multi-gigabyte `.pt` weight checkpoints are archived outside Git due to repository size limits; their SHA-256 digests and provenance metadata are recorded in [`reports/reviewer01/CHECKPOINTS.csv`](reports/reviewer01/CHECKPOINTS.csv) and [`reports/reviewer03/evidence/run_provenance.json`](reports/reviewer03/evidence/run_provenance.json).

---

## Acknowledgments

This work builds on the following open research resources:

- **ViGoEmotions:** Tran Quang Hung, Pham Tien Nam, Son T. Luu, and Kiet Van Nguyen, *ViGoEmotions: A Benchmark Dataset for Fine-Grained Emotion Detection on Vietnamese Texts* (EACL 2026).
- **ViSoBERT:** Nguyen et al., *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing* (EMNLP 2023).
- **Emoji2Vec:** Eisner et al., *emoji2vec: Learning Emoji Representations from their Description* (SocialNLP 2016).

---

## Citation

If you use this codebase or experimental protocol in your research, please cite:

```bibtex
@inproceedings{nguyen2027emovis,
  title     = {EmoViS: Emoji-Augmented ViSoBERT for Fine-Grained Multi-Label Emotion Recognition in Vietnamese Social Media Text},
  author    = {Nguyen, Nhat-Phat and Bui, Tran-Tan-Phat and Huynh, Gia-Han and Hoang, Van-Quy and Bui, Danh-Huong},
  booktitle = {International Conference on Autonomous Machine Intelligence (AMI)},
  series    = {Communications in Computer and Information Science (CCIS)},
  publisher = {Springer},
  year      = {2027}
}
```
