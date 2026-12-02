# Reviewer 3 matched four-cell evaluation

**Status** · CPU verification completed on 30 November 2026. Twelve distinct trained runs are represented, one per cell and seed for C0, C1, F7 and F8 (42, 1 and 7). All twelve prediction bundles passed numerical and alignment checks. All four new R1 archives matched their extracted contents byte-for-byte, with 21 files per archive. The CPU audit exactly reproduced all saved per-seed thresholds by fitting on validation. [Input audit and hashes](evidence/four_cell/input_audit.json)

## Test results

Optimized Macro-F1 and Micro-F1 use each ensemble's own validation-fitted thresholds. Seed mean and sample SD summarize the three individual fitted runs. The ensemble averages the aligned seed probabilities in float32 before fitting its own thresholds.

| Cell | Objective | Emoji branch | Seed Macro-F1 mean ± sample SD | Ensemble Macro-F1 optimized | Ensemble Macro-F1 @ 0.5 | Ensemble Micro-F1 optimized | Ensemble mAP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| C0 | Weighted BCE | Off | 0.619578 ± 0.002394 | 0.627610 | 0.629237 | 0.640212 | 0.668556 |
| C1 | Weighted BCE | On | 0.619734 ± 0.003122 | 0.623824 | 0.624671 | 0.639106 | 0.672344 |
| F7 | ASL+CB | Off | 0.606390 ± 0.004687 | 0.624817 | 0.617481 | 0.640157 | 0.672677 |
| F8 | ASL+CB | On | 0.616606 ± 0.005890 | 0.627096 | 0.616777 | 0.637159 | 0.666806 |

The per-seed table includes all four test metrics. The matched table includes seed means and sample SDs for all four metrics. Full validation and test scores are recorded per ensemble and per seed in the evaluation and audit outputs. [Per-seed test table](evidence/four_cell/per_seed_results.csv) · [Matched summary](evidence/four_cell/matched_results.csv) · [Validation and test ensemble scores](evidence/four_cell/ensemble_metrics.json)

## Paired test-row comparisons

| Contrast | Metric | Point difference | Bootstrap mean difference | 95% percentile CI | Raw two-sided p | Holm p |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| C1 − C0 | Macro-F1 optimized | −0.003785 | −0.003790 | [−0.011272, +0.003533] | 0.318868 | 0.637736 |
| C1 − C0 | mAP | +0.003787 | +0.003786 | [−0.001286, +0.008901] | 0.140386 | 0.421158 |
| F8 − F7 | Macro-F1 optimized | +0.002279 | +0.002249 | [−0.006520, +0.011280] | 0.622338 | 0.637736 |
| F8 − F7 | mAP | −0.005871 | −0.005784 | [−0.011717, +0.000194] | 0.052795 | 0.211179 |

Each comparison used the same 2,067 ordered test rows, 10,000 paired row resamples, RNG seed 42, centered two-sided bootstrap p-values and Holm adjustment across the four planned hypotheses. All four intervals contain zero. The intervals describe test-row uncertainty conditional on the fitted checkpoints and frozen thresholds. The two contrasts estimate adding the emoji branch and its fusion capacity within each objective. Moving from the C pair to the F pair changes the objective and weighting together, so an isolated objective effect, isolated weighting effect or interaction remains unestimated. [Paired table](evidence/four_cell/paired_tests.csv) · [Methods and seed provenance](evidence/four_cell/bootstrap_manifest.json) · [Evaluator interpretation](evidence/four_cell/four_cell_interpretation.md)

## Input provenance and limitations

- **C0/C1 seed 42** uses the frozen v1 R1 packet. R1 recorded prior CPU verification of checkpoints and numerical artifacts. Both local packets omit checkpoint binaries, and both original training logs are empty. The current replay independently checked the present hashes, alignment and scores.
- **C0/C1 seeds 1 and 7** use the P02 v2 exports. The command receipts bind executed seeds/configurations to zero exit codes and hashed stdout. The audit verified every available file referenced by the run checksum manifests, the canonical configs, the resolved settings and full pip freeze, the epoch CSV/JSONL against the training logs, strict checkpoint selection, and the logged checkpoint reload. The supplied checkpoint hashes identify the expected binaries. The binaries are absent, and these execution receipts attest command execution and stdout rather than independent checkpoint inspection.
- **R1 v1/v2 compatibility.** The actual contract digests differ. The adapter verified the parent digest, all shared scientific fields and all preserved training, config and resource fingerprints. v2 declares a different wrapper hash and an additional logging helper hash. Their source files were absent from the supplied packet, so the wrapper-only nature of those changes could not be independently confirmed. The declared training implementation hash, dataset hashes, model identity, resolved settings, package freeze and current outputs support the matched comparison. The adapter preserves the actual v2 contract and receipt hashes in the results while using the validated parent contract to group the compatible C runs. The adapter uses the production evaluator for the ensemble and paired analysis.
- **Data and protocol.** All four cells share exact ordered validation/test IDs, targets and the same 28 label columns. R1's canonical corpus hashes match the frozen reference and the LF-normalized v3 corpus used by R3. This audit makes no independent provider version attribution for the R1 mounts. Both pairs share the pinned ViSoBERT revision, slow tokenizer and matched preprocessing and threshold rules. The F7/F8 bundles include all six local checkpoint binaries and passed CPU revalidation.
- **Historical numbers.** The historical handoff reports C0/C1 ensemble Macro-F1 of 0.6297/0.6298 and mAP of 0.6672/0.6716. The current analysis uses the specified seed-42 packet plus the P02 seed 1/7 exports, so its estimates describe those particular fitted runs. Attributing score differences would require the historical per-seed arrays, exact fit thresholds and complete provenance. The handoff's historical one-sided p-value is for a different comparison record and test convention. Historical A3 Macro-F1 of 0.6329 remains a separate execution. [Run and checkpoint evidence](evidence/four_cell/input_audit.json)

## Verification and offline replay

The Windows CPU regression suite passed 28 of 28 methods. The historical A0/A3 checkpoint comparisons are fixture-gated and their binaries were absent. The four-cell evaluation and independent verifier both exited 0. The verifier checked all 47 evaluator output hashes, all 32 validation and test ensemble metrics with scikit-learn, the seed means and sample SDs, the four paired intervals and raw p-values, and Holm ordering. Twenty-one F7/F8 outputs, including both ensembles and their paired draw array, match the earlier F7/F8 replay. [CPU dependencies and regression scope](REVIEW_VALIDATION.md) · [Verifier output](evidence/four_cell/output_verification.json) · [Full evaluator output hashes](evidence/four_cell/evaluator_output_sha256.json) · [Portable evidence checksums](evidence/four_cell/checksums.json)

Run from the repository root with the CPU dependencies documented above. Use authorized copies of these inputs.

- Set `$packet42` to the frozen R1 seed-42 packet containing `shared_contract.json`, `pair_manifest.json`, `label_order.json` and `C0_seed42/` and `C1_seed42/`.
- Set `$packet17` to the R1 P02 export directory. It must contain `C0_seed_1.zip`, `C0_seed_7.zip`, `C1_seed_1.zip` and `C1_seed_7.zip` plus their same-named extracted directories. The input audit records the four ZIP hashes and per-run contract, receipt and checkpoint fingerprints. [Input audit](evidence/four_cell/input_audit.json)
- Set `$bundles` to the directory containing the six R3 train bundles at `F7/42`, `F7/1`, `F7/7`, `F8/42`, `F8/1` and `F8/7`. Each directory contains the bundle itself, including its checkpoint. On the original review workstation, you can omit `--r3-bundles` to use the archived lookup paths in the registry. [R3 bundle lookup and versioned notebook references](evidence/run_provenance.json)
- Set `$out` to a fresh output directory. The checked-in canonical corpus is the default. To use an equivalent copy, pass `--data-dir`. [Corpus hashes](evidence/data_manifest.json) · [F7/F8 runtime manifest](evidence/environment_manifest.json)

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python scripts/r3_four_cell.py --reference-packet $packet42 --r1-p02-packet $packet17 --r3-bundles $bundles --output-dir $out
if ($LASTEXITCODE -ne 0) { throw 'Four-cell replay failed' }
python scripts/r3_verify_four_cell.py $out
```

Compare the resulting `input_audit.json`, `evaluation/` and `output_verification.json` with the portable evidence. The full-evaluator hash map records the original bytes. Portable text evidence uses LF line endings.
