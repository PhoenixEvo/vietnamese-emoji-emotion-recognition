# Owner-run Kaggle notebook handoff

Deliverable: `notebooks/EmoViS_Strategy_B_T4x2.ipynb`. No model training or inference was performed while preparing it. All manuscript content remains unchanged.

## First session

1. Import the notebook into a new private Kaggle notebook.
2. Attach `nhatphatnguyen/vigoemotions`, enable Internet, select GPU T4 x2.
3. Leave `MODE="preflight"` and `SESSION_SEEDS=[42]`, then run all cells. Training is disabled. Preflight loads model constructors on CPU for inspection, but performs no model forward. The GPU session allocation itself still consumes quota.
4. Review the printed preflight directory: `contract.json`, `contract.sha256`, `requirements_observed.txt`, `runtime_environment.json`, `data_inventory.json`, `subset_frozen_before_scores.json`, `architecture_source.txt` and `architecture_constructor_checks.json`.
5. Verify the official input identity and current quota/session limits. To train, enter `MODE="train"`, the exact printed contract digest, `GO_TOKEN="GO"`, the input confirmation and quota/session confirmation fields. Rerun from the configuration cell. The second preflight must reproduce that digest before training is permitted.
6. Preserve the entire output after the three runs, including checkpoints, source, logs, contract and arrays. The small ZIP contains reports and arrays; it does not contain checkpoints. Do not trigger a second Save & Run All training attempt. Use the provider's save method that preserves the already executed interactive outputs, or explicitly download them before the session ends.

The notebook bundles the current decisive-runner file unchanged, fixed Emoji2Vec bytes, loss definitions and preprocessing resources. No clone of a potentially stale remote branch or additional repository dataset is required.

## Sessions two and three

Use the identical notebook. Attach all previous saved campaign outputs. Set `SESSION_SEEDS=[1]`, then `[7]` in separate sessions. Set `REFERENCE_CONTRACT_PATH` to the first session's `contract.json`, and put all previous campaign output roots in `PRIOR_ARTIFACT_ROOTS`.

Each session trains B-C0, B-C1 and B-A3 in that order for its selected seed. The resulting total is exactly nine runs. The notebook stops on a changed contract, failed run, selected seed already present in attached attempt records, insufficient declared quota, or an unverified session plan. It cannot detect a previous session that has not been attached. Do not repeat failed or completed training without a separate decision.

The previous budget estimate remains provisional: 4.5-6 wall hours / 9-12 allocated GPU-hours per three-run session; 13.5-18 wall hours / 27-36 allocated GPU-hours overall, excluding setup/transfers. This runner has not been benchmarked. Charging of both devices is a conservative assumption to confirm with the provider. No quota or session limit has been invented or hard-coded as a provider fact.

## CPU finalizer

After all nine runs, start a CPU Kaggle session, import the same notebook, attach all three complete saved outputs, set `MODE="analyze"`, and list their roots in `ANALYSIS_ARTIFACT_ROOTS`. The numerical package versions must match the training lock; if the CPU image differs, install the recorded NumPy/SciPy/scikit-learn/pandas/emoji versions before restarting Python and finalizing. The finalizer never constructs a model or reads a checkpoint. It only uses the saved probabilities, targets, IDs, thresholds, frozen membership and checksums.

Outputs include:

- Per-seed test MF1-opt, MF1-0.5, Micro-F1 and mAP; three-seed sample means/stds (ddof=1); three-seed probability-ensemble results.
- Per-seed and ensemble emoji/nonemoji metrics, and per-label supports. Micro-F1 uses the validation-optimized thresholds. All 28 labels remain in macro averages; undefined label F1 and absent-positive AP contribute zero.
- Two-sided centered paired-bootstrap approximate p-values, 10,000 resamples with RNG seed 42, and marginal 95% percentile intervals for ensemble MF1-opt differences. Thresholds remain fixed from full validation. The p-value is `(1 + count(abs(delta_star-delta_observed) >= abs(delta_observed))) / (B+1)`.
- One Holm-Bonferroni family of four comparisons: full B-C1-C0, full B-A3-C0, emoji B-C1-C0 and nonemoji B-C1-C0. The intervals are marginal rather than multiplicity-adjusted. Comment-level uncertainty is conditional on the fitted seed models; it is not a confidence interval over training seeds.
- Complete source/data/environment provenance, checksums and saved bootstrap distributions. Historical predictions are not substituted for missing new runs.

The emoji membership rule is `bool(emoji.emoji_list(raw_text))` with emoji 2.15.0, excluding textual aliases/emoticons. Membership is fixed before scores. The old branch's exact codepoint lookup, OOV-zero averaging, and preprocessing are reused unchanged and documented separately. The 26.03% historical Table 1 value is never changed; the preflight reports any discrepancy explicitly. A branch contrast still includes the fusion head's extra capacity.

No automatic interpretation, attribution, significance prose, title change or paper edit occurs. Preserve null and negative results. Actual multi-session execution must be disclosed in later paper additions after owner approval of the new numbers.

## If the input directory cannot be identified

Run this read-only command in the owner's normal terminal and provide its output:

```powershell
kaggle datasets files nhatphatnguyen/vigoemotions --csv --page-size 100
```

The notebook looks for a unique directory containing `train.csv`, `val.csv` and `test.csv`. Use the printed candidate paths to set `DATA_DIR` explicitly when multiple valid directories are attached. Do not rename, rewrite or select rows to satisfy an assertion.

## Verification and exact edit record

Verification uses `tests/test_strategy_b_notebook.py`: synthetic Macro-F1 including absent labels, signed paired differences, reproducible bootstrap draws, identical-system null behavior, Holm adjustment, invalid-array rejection, GO/quota/session guards, notebook syntax/default safety, embedded checksum validation and byte-for-byte reuse of legacy source/resources. No real data scores, neural network forwards or GPU smoke training are part of these tests. PyTorch, scikit-learn and a CUDA runtime are unavailable in the local verification interpreter; GPU execution, model/loss numerics and full dependency installation remain untested locally. Kaggle preflight must pass before training.

| Exact location | Before | After |
|---|---|---|
| scripts/strategy_b_campaign.py:1 | File absent | New approved campaign runner, preflight contract, execution gates, matched training and CPU finalizer |
| scripts/build_strategy_b_notebook.py:1 | File absent | Reproducible notebook builder with a checksummed self-contained payload |
| notebooks/EmoViS_Strategy_B_T4x2.ipynb:1 | File absent | New notebook, unexecuted, defaulting to preflight; training and CPU finalization are separate modes |
| tests/test_strategy_b_notebook.py:1 | File absent | Synthetic scientific and static notebook checks |
| docs/STRATEGY_B_NOTEBOOK_HANDOFF.md:1 | File absent | This handoff and change record |

Existing `main.tex`, `references.bib`, notebooks, code modules, datasets and result tables were not edited. No new hard within-paper contradiction was established during this code preparation. This handoff replaces the metadata-collector workflow as the requested owner-run route; the earlier collector and its report are retained.

Implementation references: [Hugging Face snapshot downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download), [PyTorch DataParallel](https://docs.pytorch.org/docs/main/generated/torch.nn.DataParallel.html). These are implementation references, not added paper citations.
