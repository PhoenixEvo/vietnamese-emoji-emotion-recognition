# R3-P0-01 — Repository and evidence audit

**Status:** CPU audit complete. F8/F7 launch blocked pending protocol, runner and GPU approval. Audit date 2026-11-27 (Asia/Saigon).

| Git item | Observed |
|---|---|
| Original checkout | `WORKSTATION_USER_HOME/Study/NCKH/EmoViS/vietnamese-emoji-emotion-recognition`, clean on `main` |
| Audit checkout | `WORKSTATION_USER_HOME/Study/NCKH/EmoViS/vietnamese-emoji-emotion-recognition-reviewer03` |
| Audit branch | `revision/reviewer03-matched-pipeline` |
| Starting revision | `8cab79a1d673aa075c9d575180a3192e4c5705da` |
| Delivery | Local files on the audit worktree. Zero model training, inference or Kaggle kernel executions. |

The submitted PDF, companion TeX, review and both balanced handoffs were inspected. Reviewer 3 asks for a matched A3 ensemble as the resource-constrained alternative to a factorial, and for emoji-present evidence or an alternative representation. Reviewer 3 owns F8/F7, the shared manifest and evaluation and eventual integration. Reviewer 1 owns C0/C1 training and reuse, coverage, subgroup analysis and the C2 reuse investigation. Shared contract below. Sources: `../EmoViS-Public.pdf` pp. 3–10, `../EmoViS-Public-reviews.md` Reviewer #3, `../Handoff/EmoViS_Reviewer03_Agent_Handoff_Balanced.md` §§2–6, `../Handoff/EmoViS_Reviewer01_Agent_Handoff_Balanced.md` §§2, 5–6.

## Canonical data and environment

| Split | Rows / unique IDs | Raw label entries / binary positives | Target shape |
|---|---:|---:|---|
| Train | 16,531 / 16,531 | 31,545 / 31,545 | 16,531 × 28 |
| Validation | 2,066 / 2,066 | 3,958 / 3,958 | 2,066 × 28 |
| Test | 2,067 / 2,067 | 3,942 / 3,942 | 2,067 × 28 |

Pairwise cross-split ID overlap is zero. The 28 columns follow integer IDs 0–27 from `docs/label_dict.json`, independently verified against both loaders. [data_manifest.json](evidence/data_manifest.json) gives raw and LF CSV SHA-256, ordered-ID, label-order, and binary matrix SHA-256, per-class supports, and source/config hashes. Ordered JSON IDs and uint8 multi-hot arrays are under `artifacts/reviewer03/audit/` for all splits. Each worktree CSV is byte-identical to the original Windows checkout. Each LF-normalized CSV matches the checked-in Git blob and the stored historical C3 split hash. The brief supplies the Kaggle byte comparison. The numeric Kaggle dataset version and exact mount bytes remain launch-preflight items. Canonical data are the three CSVs under `data/vigoemotions`.

The historical duplicate was label 12 at zero-based test row 1665, ID `you002641`. The local Git fix is `473711ff1034f190fe1e9f8e4a00b59bdeed02f8`. Its parent has `[11,8,12,9,12]`, the canonical row has `[11,8,12,9]`, and the entire binary target matrix is identical before and after. The extended test copy still has the duplicate and is excluded. The prior audit cites `2ee0104`, which this clone cannot resolve. Evidence: `data_manifest.json`, `logs/correct_duplicate_commit.stdout.log`, `logs/old_commit.stderr.log`.

Emoji2Vec contains 1,661 entries of width 300. SHA-256 `ca13da2b9a5329ee346d75f49a821e56c990373f637086a7e70cbc96c2fda11c`. `emoji==2.15.0` detects 536/2,067 (25.9313%) test comments using `emoji_list` and 529/2,067 (25.5926%) by codepoint membership. The submitted 26.03% is detector-dependent and unverified by either check. [Coverage output](../../artifacts/reviewer03/audit/cli-data/emoji_coverage_comparison.csv).

The audit ran on Windows host `HGiaHan`, Python 3.10.11, PyTorch 2.12.0+cpu, Transformers 5.12.0 and NumPy 2.2.6. The proposed Kaggle pins are separate from these observations. Historical C3's saved environment describes the reconstruction host (Transformers 5.0.0, PyTorch 2.10.0+cu128, two T4s, unknown Git SHA). That file cannot establish the seed training environment. The paper reports Transformers 4.52.4 for C0/C1/C2. Exact ViSoBERT model and tokenizer revisions for historic seed runs remain unknown. Current Kaggle image, accelerator availability, immutable model revision and full package lock remain preflight items. [environment_manifest.json](evidence/environment_manifest.json).

## Saved prediction evaluation

`audit_inputs.py` checked the historical C3, 4A-A3 and reference 4A-A0 seed and ensemble bundles. Validation/test shapes are 2,066 × 28 and 2,067 × 28. All inspected probabilities were finite and in [0,1]. All target matrices exactly match the canonical CSVs row by row and column by column. The 4A JSON IDs match canonical order. Historical C3 seed JSON IDs also match, with provenance marking them as reconstructed from the raw CSV. Its ensemble lacks ID JSONs. The ensemble test prediction CSV directly binds matching ordered IDs to the exact test probabilities. For validation, the evidence is the exact ordered target matrix and seed-wise averaging, without independently exported original inference IDs. Same-target rows can be permuted without changing a target matrix. Keep this limitation in historical use and require native IDs for new matched results.

Both C3 and 4A ensembles equal the mean of their own three seeds in validation and test using the published bundle's accumulation convention (native float32 for C3, float64 then float32 for the verified 4A copies). The validation-only refits match each stored threshold vector to tolerance `1e-7`, with per-bundle deltas recorded. Thresholds use the ascending 0.05–0.94 grid, first maximum, clipping [0.15,0.85], fallback 0.5 for fewer than 10 validation positives, and `p >= threshold`. Report fixed and tuned Micro-F1 explicitly. Test sets never enter the threshold fit. [Per-bundle measurements](../../artifacts/reviewer03/audit/historical_metrics.json).

| Saved ensemble | MF1-opt | MF1@0.5 | Micro-F1 tuned | Micro-F1@0.5 | mAP |
|---|---:|---:|---:|---:|---:|
| Historical C3, seeds 42/1/7 | 0.6329413413 | 0.6308842100 | 0.6485759687 | 0.6463195691 | 0.6878154928 |
| 4A-A3, seeds 42/1/7 | 0.6368367639 | 0.6104658709 | 0.6518554101 | 0.6206278027 | 0.6875074292 |

Two independent paths ran locally. `emovis_cli.py compute-metrics` reads the historical C3 ensemble; `build-ensemble` rebuilds the 4A-A3 seed average. The audit helper checks both families against their constituents and computes metrics with scikit-learn. These are CPU re-evaluations of saved predictions. Historical C3 per-seed tuned MF1 values round to 0.6316, 0.6225 and 0.6319, with mean 0.628655 and sample SD 0.005361. The 4A-A3 seed results are 0.619027, 0.618778 and 0.622439, with mean 0.620081 and sample SD 0.002045. Outputs: `artifacts/reviewer03/audit/cli-c3/`, `cli-4a-a3/` and `historical_metrics.json`.

## Submitted Table 4 reconciliation by cell

Submitted PDF p. 8 and `../AMI2026/main.tex`, lines 192–204. Seed SD means sample SD unless explicitly specified. `historical_metrics.json` contains both SD conventions and separates fixed from tuned Micro-F1. `metric_source_evidence.json` verifies archived Git arrays and the appendix path.

| Submitted row and metric | Printed | Evidence and disposition |
|---|---:|---|
| Original ViSoBERT report, MF1-opt column | 0.6150 | The benchmark publication reports ViSoBERT Macro-F1 of 61.50% for the best preprocessing choice (raw emoji). The baseline's threshold protocol and underlying predictions were outside this audit. Other cells in this row are blank in Table 4. [Primary benchmark report](https://aclanthology.org/2026.eacl-long.129/) |
| A0, MF1-opt | 0.6173 ± 0.0052 | Traced to `e023716:outputs/c3_clean/multi_seed_results.csv` and its `paper_numbers_summary.md`. The archived A0 test arrays are byte-identical to verified A0, but verified validation refits and seed metric JSONs give 0.616242 ± 0.004579. The threshold snapshot behind the old aggregation is unresolved. |
| A0, MF1@0.5 | 0.6147 ± 0.0063 | Reproduced from verified 4A-A0 and same seed scores in the archived aggregation, 0.614693 ± 0.006281. |
| A0, Micro-F1 | 0.6378 ± 0.0030 | Unresolved. 4A-A0 gives tuned 0.631553 ± 0.003755 and fixed 0.631389 ± 0.007872. The appendix uses fixed 0.5 and these archived A0 test inputs. |
| A0, mAP | 0.6533 ± 0.0017 | Verified 4A-A0 arrays and appendix inputs yield 0.653334. Population SD 0.001667 rounds to the print, while sample SD 0.002042 follows the appendix code. Original SD source/convention unresolved. |
| A3, MF1-opt | 0.6201 ± 0.0020 | Reproduced from 4A-A3 in `summary_seeds.csv`, the archived seed aggregation and validation-derived refit, 0.620081 ± 0.002045. |
| A3, MF1@0.5 | 0.5857 ± 0.0008 | Reproduced from 4A-A3, 0.585692 ± 0.000802. Same seed values in the archived aggregation. |
| A3, Micro-F1 | 0.6316 ± 0.0021 | Unresolved. 4A-A3 tuned 0.633675 ± 0.000535 and fixed 0.595349 ± 0.000681. Historical seed 42's tuned **Macro**-F1 rounds to 0.6316, which does not establish this Micro-F1 cell's source. |
| A3, mAP | 0.6618 ± 0.0011 | Verified 4A-A3 arrays and appendix lineage yield 0.661811. Population SD 0.001051 rounds to the print, while sample SD 0.001288 follows the appendix code. Original SD source/convention unresolved. |
| Historical A3 ensemble, MF1-opt | 0.6329 | Reproduced from C3 probabilities at 0.6329413413. The C3 finalizer, saved metrics and `artifact_reconstruction.json` establish the lineage. |
| Historical A3 ensemble, MF1@0.5 | 0.6214 | Unresolved. C3 gives 0.630884. 4A-A3 and the appendix input give 0.610466. |
| Historical A3 ensemble, Micro-F1 | 0.6550 | Unresolved under both cutoffs in each available ensemble. A 0.6550 notebook print is a seed-7 **validation tuned Macro-F1**, a different split and estimand. |
| Historical A3 ensemble, mAP | 0.6875 | The appendix calls the archived `ensemble_emoviscb_test_probs.npy` “EmoViS-Ens.” Git blobs at `e023716` show that it is the exact float32 average of the three 4A-A3 test arrays (verified ensemble differs by at most one float32 ULP), and recomputation gives 0.6875074292. Historical C3 gives 0.6878154928. The appendix source identifies the 4A number's lineage, and contains no saved execution output linking a particular export to the manuscript. |

The historical C3 MF1-opt and 4A mAP cannot be supported as a single-run result by available arrays. Ask the lead for the original Table 4 export, the A0 validation threshold snapshot behind the legacy opt values, the seed Micro-F1 calculation and the SD convention. If unavailable, propose one consistent bundle and disclose the changes through manuscript review.

## Shared Reviewer 1 prediction contract

| Object | Required fields and checks |
|---|---|
| Source data | One cohort in canonical row order. Save reporting hashes and artifacts from `data_manifest.json`, including CSV raw/LF SHA-256 with version and file listing, ordered label hash and IDs and canonical target matrix hashes. JSON ID arrays contain strings from the dataset loader. Numbered label IDs index columns. |
| Seed run | Immutable run ID, cell, integer seed from {42,1,7}, approved recipe ID, raw and resolved config/hash, Git commit and packaged code/resource hashes, dataset revision and split hashes, runtime/library/model/tokenizer/Emoji2Vec hashes, topology and precision, exact CLI/logs/exit and best checkpoint reference/hash. Save validation selection metric, curve, epoch and tie rule. |
| Prediction bundle | `val_ids.json`, `test_ids.json` (NPY string arrays accepted only with explicit round-trip validation), `labels.json`, `{val,test}_{targets,probs}.npy`, `thresholds.json`, run manifest and file checksums. Require exact ID lists and presence, uniqueness, shape, canonical targets and label order; probabilities finite in [0,1], sigmoid output, row IDs emitted from the same ordered prediction iterator. Reject mismatches and prevent canonical ID stamping onto unverified predictions. |
| Ensemble | Exactly one verified seed per {42,1,7} for a single configuration and compatible approved protocol. Log source runs, average aligned validation and test arrays separately, fit fresh thresholds from mean validation, record source array/target/threshold hashes and save both mean probability arrays with IDs. Report per-seed metrics, mean ± sample SD and ensemble metrics separately. |
| Paired comparison | Compare F8−F7 and C1−C0 within pair. Match ordered val/test IDs, labels, target hashes and provenance before use. Apply each system's frozen full-validation thresholds. On each of 10,000 shared test-row draws (proposed RNG seed 42) compute tuned Macro-F1 and threshold-independent macro average precision over the same rows in both systems. Report signed delta, 95% percentile interval, named p-value convention and Holm correction family approved before reading results. A centered two-sided Monte Carlo test with add-one and a primary family of the four full-test pair × metric hypotheses is proposed. Include subgroup sample counts and supports if Reviewer 1 uses them, label them exploratory, define absent-label AP/F1 as zero and retain conditional-on-checkpoints interpretation. |

### Utility enforcement at the base commit

| Utility | Supported | Gap |
|---|---|---|
| `emovis_cli.py validate-artifacts` (626–695) | Checks targets/ranges, validates IDs if JSON or NPY exists, recomputes threshold delta, inspects a checkpoint if found. | Missing IDs/checkpoint and a nonzero threshold delta can still pass. |
| `build-ensemble` (736–827) | Checks canonical targets, optionally JSON IDs, and known checkpoint signatures. Refits validation thresholds. | Requires only ≥2 dirs and permits repeated dirs, absent seed identities and missing JSON IDs. The logged negative probe succeeded using the same ID-less C3 ensemble twice. |
| `compute-metrics` (698–734) | Recomputes validation thresholds and test metrics from four explicit arrays. | Four arrays alone do not meet the ID and provenance contract. |
| `paired-stats` (829–914) | Comment-level Macro-F1 bootstrap, emoji partitions, exact per-class McNemar with Holm; uses saved thresholds. | Optional test JSON IDs, no required validation bundle or validation threshold refit and no paired mAP. Logged same-bundle probe succeeds with missing ID JSON. |
| `strategy_b_campaign.py analyze` (553–683) | Requires exactly nine distinct completed (cell, seed) identities across its three cells, common contract/checksums, mandatory ordered val/test NPY IDs and targets, validation refit for ensembles, descriptive mAP and paired MF1. | Hard-coded B-C0/B-C1/B-A3 matrix; lacks F7/F8 and paired mAP. Contract ID hash encoding differs from this audit, so convert only through validated string sequences. Requires the whole campaign and cannot substitute legacy arrays. |

## Missing artifacts and smallest retrieval

- The four checkpoint paths conditional in `tests/test_reproducibility.py:146–163,261–277` are A0 seed 42 and 4A-A3 seeds 42/1/7, each named `best_checkpoint.pt` below the corresponding verified seed directory. They are absent locally. The test result counts those test methods as passing while bypassing checkpoint-dependent assertions. A direct A3 seed-42 dry run established the missing path. The smallest header/strict-load and mixed-architecture sentinel retrieval is two files, `artifacts/verified/4a_A0_baseline_cls_wbce/seed_42/best_checkpoint.pt` and `artifacts/verified/4a_A3_emovis_mean_asl_cb/seed_42/best_checkpoint.pt`. Add A3 seeds 1 and 7 only to exercise the remaining per-seed header branches or for approved reuse. Prior verified manifests record each expected SHA-256 and size. No checkpoint is needed to reproduce the saved-array metrics.
- To identify the original C3 architecture, request a **single** original best checkpoint with its run configuration/log and producer/ref, then request the other two only if whole-series verification is necessary. `artifact_reconstruction.json` identifies the three source bundle roots in `nhatphatnguyen/vigoemo-artifacts`. Exact filenames logged for seeds 1 and 7 are `ASL_Emoji_CB_ensemble_seed1_seed1.pth` and `ASL_Emoji_CB_ensemble_seed7_seed7.pth`. The seed-42 bundle is `ASL_Emoji_CB__seed42`, and its original checkpoint filename is unverified. Fetch a manifest or file listing first. These are historical evidence retrievals and are separate from the later training inputs.
- F7 has no local run bundle and F8 has no complete, matched candidate. Its historical C3 and 4A candidates have usable probability evidence, with missing checkpoints and experiment identity, preprocessing, or environment limitations. C0/C1/C2 reuse remains with Reviewer 1. No full Drive archive is required for this CPU audit.

## Acceptance and decisions

| Criterion | Result |
|---|---|
| Separate worktree, exact starting commit, local-only handoff | Met. Recheck with `git worktree list --porcelain`, and `git -C ../vietnamese-emoji-emotion-recognition status --short --branch`. |
| Dataset/ordered samples/labels/targets and embedding | Met for local sources and historical arrays, with explicit Kaggle version and native legacy validation ID limitations. |
| Loss, code, CLI and exact saved metrics | Met. Printed Table 4 sources remain open where listed. |
| CPU tests and missing checkpoints | Executed. Checkout suite 18/19, LF fixture subset 9/9 and reproducibility subset 10/10 with conditional assertions, documented in TEST_SUMMARY. |
| Shared interface and six planned seed rows | Met in this handoff. Reviewer 1 review and strict runner integration are pending. |
| Exact GPU blockers | Resolve reference recipe and comparison scope, approve shared change set and IDs, record Kaggle dataset version, pin ViSoBERT and environment, pass CPU smoke and approved Kaggle preflight, confirm GPU capacity and queue. Historical checkpoint retrieval is conditional on a lead decision to verify exact original architecture or reuse. |

The two planned matched pairs estimate within-pair branch effects. A fused branch also changes head capacity. The two losses change together with CB across pairs, so their individual contributions remain unidentified. Cross-pair comparisons require verification of protocol compatibility.
