# Reviewer 3 matched F7/F8 results

**Status** · Six of six training runs verified on 30 November 2026. F7 and F8 share the same text descriptions, masked-mean ViSoBERT, ASL with training-only class-balanced positive-term weights, and validation protocol. F8 adds the Emoji2Vec branch and fusion head. This comparison estimates the effect of that branch under ASL+CB. [F7 configuration](../../configs/canonical/f7_r3_matched.yaml) · [F8 configuration](../../configs/canonical/f8_r3_matched.yaml)

## Test results

| Cell | Seed Macro-F1 mean ± sample SD | Ensemble Macro-F1 optimized | Ensemble Macro-F1 at 0.5 | Ensemble Micro-F1 optimized | Ensemble mAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| F7 | 0.606390 ± 0.004687 | 0.624817 | 0.617481 | 0.640157 | 0.672677 |
| F8 | 0.616606 ± 0.005890 | 0.627096 | 0.616777 | 0.637159 | 0.666806 |

| F8 − F7 | Test point estimate | 95% paired percentile interval | Raw two-sided p |
| --- | ---: | ---: | ---: |
| Macro-F1 optimized | +0.002279 | [−0.006520, +0.011280] | 0.622338 |
| mAP | −0.005871 | [−0.011717, +0.000194] | 0.052795 |

Both intervals contain zero. The test uses 10,000 paired resamples of aligned test rows with RNG seed 42 and a centered two-sided bootstrap p-value. The intervals describe test-row uncertainty conditional on the fitted checkpoints and thresholds. Seed sample SD describes variation across the three fitted seeds. Each ensemble averages aligned probabilities and fits thresholds on its averaged validation probabilities before applying them to test. mAP uses continuous probabilities across the 28 ordered labels. The historical A3 ensemble score of 0.6329 belongs to a separate execution. [Per-seed test scores](evidence/per_seed_results.csv) · [Seed and ensemble summary](evidence/matched_results.csv) · [Validation and test ensemble metrics](evidence/ensemble_metrics.json) · [Paired results](evidence/paired_tests.csv) · [Bootstrap method](evidence/bootstrap_manifest.json)

The integrated evaluation now covers 12 runs across C0, C1, F7 and F8. The F8–F7 estimates and raw p-values above match the four-cell replay. The Holm-adjusted p-values across the four planned tests are 0.637736 for optimized Macro-F1 and 0.211179 for mAP in the F8–F7 contrast. The integrated report records both contrasts and the limits on C0/C1 checkpoint and wrapper provenance. [Four-cell results and replay](FOUR_CELL.md)

## Run provenance and access

The six train exports retain checkpoint and epoch history, validation/test targets, predictions, ordered IDs and labels, validation-selected thresholds, configuration and the matching preflight receipt. The CPU evaluator checked hashes, winning epoch, checkpoints, exact alignment and threshold refits. The same dataset release and runtime were verified on all six runs. The portable registry records run IDs, notebook versions, bundle paths relative to the worktree root and hashes for the source, records and each bundle member. It also preserves the distinct source hashes for two files that lost a trailing blank line during review cleanup. [Portable registry and bundle provenance](evidence/run_provenance.json) · [Data manifest](evidence/data_manifest.json) · [Environment manifest](evidence/environment_manifest.json) · [Evidence checksums](evidence/checksums.json)

On the original review workstation, use the six downloaded bundles at the local paths in the portable registry and the frozen Reviewer 1 reference packet. On another checkout, obtain the authorized copies by run ID and version, then place them in a directory of your choice. The data manifest provides SHA-256 checks for the canonical splits and version-3 Kaggle source. The bundled code hashes refer to the scientific executions on base commit `8cab79a1d673aa075c9d575180a3192e4c5705da`. An existing preflight receipt belongs to its original payload.

## Offline replay

Run from the repository root. Set `$packet` to the approved Reviewer 1 packet containing `shared_contract.json`, `pair_manifest.json`, and `label_order.json`. Set `$bundles` to the directory containing the six verified `bundle` directories, arranged as `F7/42`, `F7/1`, `F7/7`, `F8/42`, `F8/1`, and `F8/7`. Set `$out` to a fresh output directory.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$f7 = 42, 1, 7 | ForEach-Object { Join-Path $bundles "F7/$_" }
$f8 = 42, 1, 7 | ForEach-Object { Join-Path $bundles "F8/$_" }
python scripts/r3_evaluate.py --reference-packet $packet --cell F7 @f7 --cell F8 @f8 --draws 10000 --rng-seed 42 --output-dir $out
```

Compare the per-seed, matched and paired tables to the checked-in evidence. The provenance lists original output hashes, including the stored draw array and ensemble arrays. `checksums.json` covers the portable evidence files with LF line endings. [Evaluator](../../scripts/r3_evaluate.py) · [CPU regression and dependencies](REVIEW_VALIDATION.md)
