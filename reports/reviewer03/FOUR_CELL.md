# Reviewer 3 canonical four-cell evaluation

**Status on 2 December 2026** · The canonical analysis uses all six C0/C1 runs from the same Reviewer 1 P02 campaign, with seeds 42, 1 and 7 in each cell, plus the same six verified Reviewer 3 F7/F8 runs. This replaces the November 30 analysis that combined C0/C1's November 26 seed 42 with P02 rerun seeds 1 and 7. The earlier results remain available for provenance. [Input audit](evidence/four_cell/input_audit.json) · [Superseded comparison](evidence/four_cell_superseded_20261130/ensemble_metrics.json)

## Full-test results

All four cells use aligned validation/test IDs, binary targets and 28 ordered labels. Each ensemble averages the probabilities of seeds 42, 1 and 7 in float32, fits thresholds on its averaged validation probabilities and freezes them for test. Optimized Macro-F1 and Micro-F1 use those thresholds. Seed means and sample SDs describe the individual runs.

| Cell | Objective | Emoji branch | Seed Macro-F1 mean ± sample SD | Ensemble Macro-F1 optimized | Ensemble Macro-F1 @ 0.5 | Ensemble Micro-F1 optimized | Ensemble mAP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0 | Weighted BCE | Off | 0.620312 ± 0.003247 | 0.628078 | 0.628553 | 0.639424 | 0.669025 |
| C1 | Weighted BCE | On | 0.619401 ± 0.003436 | 0.626445 | 0.623953 | 0.640212 | 0.672642 |
| F7 | ASL+CB | Off | 0.606390 ± 0.004687 | 0.624817 | 0.617481 | 0.640157 | 0.672677 |
| F8 | ASL+CB | On | 0.616606 ± 0.005890 | 0.627096 | 0.616777 | 0.637159 | 0.666806 |

[All 12 per-seed results](evidence/four_cell/per_seed_results.csv) · [Seed and ensemble summaries](evidence/four_cell/matched_results.csv) · [Validation and test scores](evidence/four_cell/ensemble_metrics.json) · [Full-precision manuscript values](evidence/four_cell/manuscript_metrics.json)

| R3 full-test contrast | Metric | Point difference | 95% paired percentile CI | Raw two-sided p | Holm p |
| --- | --- | ---: | --- | ---: | ---: |
| C1 − C0 | Macro-F1 optimized | −0.001633 | [−0.009404, +0.006138] | 0.682332 | 1.000000 |
| C1 − C0 | mAP | +0.003617 | [−0.001464, +0.008560] | 0.155984 | 0.467953 |
| F8 − F7 | Macro-F1 optimized | +0.002279 | [−0.006520, +0.011280] | 0.622338 | 1.000000 |
| F8 − F7 | mAP | −0.005871 | [−0.011717, +0.000194] | 0.052795 | 0.211179 |

R3 uses 10,000 paired test-row draws over the same 2,067 observations, NumPy *default_rng(42)*, centered two-sided bootstrap p-values and Holm correction across the four rows above. Intervals are marginal and conditional on the fitted ensembles and their validation thresholds. All four include zero. Both comparisons measure adding the Emoji2Vec branch and fusion capacity within one objective. Comparing across the two objectives changes loss and weighting together. The separate effects of ASL and CB, interactions and statistical equivalence remain unestablished. [Full-precision paired results](evidence/four_cell/paired_tests.csv) · [Bootstrap manifest](evidence/four_cell/bootstrap_manifest.json)

### Seed-42 reconciliation and the two RNG conventions

| Source for C0/C1 seed 42 | C0 ensemble Macro-F1 | C1 ensemble Macro-F1 | C1 − C0 | R3 raw p | R3 Holm p | R1 raw p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| November 26 original, mixed with P02 seeds 1 and 7 (superseded) | 0.627610 | 0.623824 | −0.003785 | 0.318868 | 0.637736 | 0.325067 |
| November 27 P02 reruns, all three seeds from one campaign (canonical) | 0.628078 | 0.626445 | −0.001633 | 0.682332 | 1.000000 | 0.676632 |

The seed-42 predictions differ on both splits despite matching order and targets. Replacing them changes the mean probabilities and the ensemble's validation-fitted thresholds. The independent verifier reconstructed both scenarios directly. For the separate R1 P02 single-test analysis, *RandomState(42)* reproduced **all 10,000 saved draws exactly**, including the canonical CI [−0.009254, +0.006262] and p = 0.676632. R3 retains its documented RNG for the four full-test hypotheses. The two RNGs produce different row draws even with seed 42. Both use the same canonical point difference. The F7/F8 outputs, draw array and raw tests match the prior replay. Its Macro-F1 Holm p changes because the C tests in the multiplicity family changed. [Independent comparison](evidence/four_cell/output_verification.json) · [Superseded R3 paired table](evidence/four_cell_superseded_20261130/paired_tests.csv)

## Exploratory Unicode-emoji subgroups

| Contrast | Group | n | Control Macro-F1 | Branch-on Macro-F1 | Difference | 95% paired percentile CI | Raw p |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| C1 − C0 | Emoji present | 536 | 0.613454 | 0.624610 | +0.011156 | [−0.009966, +0.031717] | 0.288771 |
| C1 − C0 | Emoji absent | 1,531 | 0.622897 | 0.619426 | −0.003471 | [−0.012513, +0.005473] | 0.445055 |
| F8 − F7 | Emoji present | 536 | 0.605972 | 0.611569 | +0.005598 | [−0.011816, +0.022484] | 0.530147 |
| F8 − F7 | Emoji absent | 1,531 | 0.620675 | 0.622083 | +0.001408 | [−0.009537, +0.012606] | 0.797720 |

P04 defines presence by *emoji.emoji_list* on raw text using *emoji==2.15.0*. This Unicode sequence definition differs from membership in the branch's codepoint detector, which yields 529 test comments. The supplied packet omits original mask copies, the row-mask CSV and original per-draw subgroup files. Both locally reconstructed binary NPY masks match R1's SHA-256 exactly. The F7/F8 handoff ZIP matches the input hash R1 cited, and its arrays match the local ensembles. The verifier recalculated subgroup points, intervals and p-values with full-validation thresholds frozen and 10,000 paired subgroup-row draws using *RandomState(42)*. All four intervals contain zero. The table reports exploratory raw p-values. No new pooled Holm family or interaction test was applied. The two November 26 C0/C1 rows in the P04 delivery are archived results from a different ensemble. [Subgroup results](evidence/four_cell/subgroup_results.csv) · [Mask hashes, per-label support and input verification](evidence/four_cell/p04_verification.json)

## Provenance and remaining limits

- **Canonical C0/C1.** Each run starts with *R1V2-p02-rerun-20261127-*. The six command and producer verification receipts, epoch evidence, model and runtime pins, source/config hashes, label ordering, arrays and exact validation refits were checked. The earlier seed-42 folder supplies the frozen protocol and calibration reference metadata. Its fitted outputs appear only in the explicit historical diagnosis. The two canonical seed-42 identities carry new receipts and a common P02 campaign hash.
- **R1 source delivery.** All 191 packet hashes and all 166 present original-producer manifest entries checked. The 12 producer entries absent here include six checkpoint binaries, three frozen sources, the original input manifest and two logging-smoke files. R1's checkpoint verification receipts and expected hashes are present. The local review cannot inspect those checkpoint binaries or substantiate source changes as logging-only. R1 and R3 canonical corpus content, normalized split hashes, IDs and labels agree. The Kaggle provider version for R1's own mount remains unverified.
- **F7/F8 and historical A3.** The six unchanged R3 bundles passed the same data and checkpoint checks. F8 is the A3-family configuration under the approved shared protocol. The historical *0.6329* remains the original C3 array-derived result, and the original training execution differs. The published historical row's *0.6875* has later 4A-A3 array lineage. [Original F7/F8 report and historical scope](REPORT.md) · [Run source artifacts](evidence/run_provenance.json)

## Offline replay

Run from the repository root with the Windows CPU dependencies in [REVIEW_VALIDATION.md](REVIEW_VALIDATION.md), including *emoji==2.15.0* for subgroup verification. Use authorized source copies. The reference packet supplies the frozen contract, manifests and reference C0/C1 config/pip files. Point the P02 argument at the December 2 packet root containing *input_sha256.json*, *canonical/* and *comparison_old_seed42/*. Point the P04 argument at the directory containing *P04_results.json* and the full-precision CSV. The default corpus is the tracked *data/vigoemotions* split directory. For alternate copies of the approved R3 bundles, pass *--r3-bundles* with direct bundle directories laid out as *F7/42*, *F7/1*, *F7/7*, *F8/42*, *F8/1* and *F8/7*. Pass *--r3-handoff* to the P04 checker if its verified exchange ZIP is elsewhere.

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$reference = '../Reviewer03_C0_C1_seed42_20261127'
$p02 = '../P02_R3_discrepancy_evidence_20261202'
$p04 = '../P04_Reviewer03_tables_20261202'
$out = 'artifacts/reviewer03/R3_FINAL_RECONCILE/fresh_replay'
python scripts/r3_four_cell.py --reference-packet $reference --canonical-p02 $p02 --output-dir $out
if ($LASTEXITCODE -ne 0) { throw 'Canonical replay failed' }
python scripts/r3_verify_four_cell.py $out --canonical-p02 $p02
if ($LASTEXITCODE -ne 0) { throw 'Four-cell verification failed' }
python scripts/r3_verify_p04.py --replay $out --p02 $p02 --p04 $p04
if ($LASTEXITCODE -ne 0) { throw 'P04 verification failed' }
```

All three validation commands exited 0. The verifier checked all 47 output hashes, 32 independent scikit-learn ensemble metrics, 14 P02 array comparisons, the 10,000 R1 draws and all four Holm p-values. P02's signed binary targets and R3's unsigned binary targets have identical values. The F7/F8 comparison checked 21 prior output hashes including its draw array. The Windows CPU regression passed 28/28 methods. Optional historical checkpoint assertions remain conditional on unavailable fixtures. [Executed commands and log hashes](evidence/four_cell/reconciliation_commands.json) · [Evaluator output hashes](evidence/four_cell/evaluator_output_sha256.json) · [Portable evidence checksums](evidence/four_cell/checksums.json)
