# Reviewer 3 final handoff checklist

**7 December 2026 · Canonical evidence handoff**

This update follows [PR #1](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/pull/1), which merged the earlier four-cell analysis into main at *a56eacb07d8cf79c1f4d86a9bdfed03124769ac1*. The canonical reconciliation and the current closeout status are in [PR #2](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/pull/2). [Canonical four-cell report](FOUR_CELL.md) · [Manuscript values at full precision](evidence/four_cell/manuscript_metrics.json)

| Handoff item | Status | Evidence or remaining action |
| --- | --- | --- |
| R3-P0-01 Repository audit and shared contract | Complete | Audited source, dataset, label order, split hashes, runtime, loss and CLI. Original historical source and checkpoints remain limited as documented. [Repository audit](REPOSITORY_AUDIT.md) · [Loss audit](loss_semantics_audit.md) · [F7/F8 data](evidence/data_manifest.json) · [Runtime](evidence/environment_manifest.json) |
| R3-P0-02 Matched A3-family F8 | Complete within approved protocol | Three verified training seeds 42, 1 and 7. The original C3 training execution has unresolved provenance. [Run manifests and logs](evidence/run_provenance.json) |
| R3-P0-03 Matched F7 control | Complete | Three verified seeds with the same objective and text pipeline. F8–F7 results and prior replay hashes match. [Run provenance](evidence/run_provenance.json) |
| R3-P0-04 Canonical four-cell result | Complete | 12 predictions and threshold fits, four full-test contrasts with Holm, and the old seed-42 issue explained and replayed. R1 supplied the storage location, archive members and expected SHA-256 hashes for all six C0/C1 checkpoints. R3 matched the inventory to the producer manifest. The checkpoint binaries are stored separately. [Input audit](evidence/four_cell/input_audit.json) · [Verification](evidence/four_cell/output_verification.json) |
| R3-P0-04 R1 subgroup exchange | Complete for current quantitative evidence | R1 P04 cites the exact R3 F7/F8 exchange ZIP. Both Unicode masks and all four canonical subgroup scores, CIs and raw p-values were independently reproduced. Exploratory subgroup rows have no combined Holm family. [P04 verification and per-label support](evidence/four_cell/p04_verification.json) |
| R3-P0-05 Consistency audit and manuscript numbers | Audit and values complete | Read-only checks confirmed that the current PDF and response letter reflect canonical C0/C1, the recomputed Holm values and exploratory P04. The lead verifies the applicable author/anonymous policy and approves the final draft. [Consistency audit](manuscript_consistency_audit.md) |
| R3-P1-06 Blinded qualitative audit | Canonical workbook verified, human ratings pending | Reviewer 1 delivered the rebuilt workbook from `p02_rerun_20261127`. Reviewer 3 reproduced the 24-case roster and checked both prediction sets in each case. The coordinator holds the A/B key. Two independent human ratings, agreement and blinded adjudication are pending. |
| R3-P2-07 Optional full factorial | Out of scope, not run | F3–F6 require an explicit new scope and budget. Current estimates describe the two within-objective branch-plus-fusion contrasts. |
| Canonical follow-up review and merge | Pending maintainer review | The scientific cross-file review and PDF visual check passed. PR #1 was approved and merged on December 2. The maintainer review and merge of PR #2 are pending. |

## Reviewer 1 and Reviewer 3 closeout

1. The checkpoint storage handoff is complete. Reviewer 3 matched all six canonical run IDs and checkpoint SHA-256 records against the producer manifest and verified both config files per run. The team archive stores the binary files. The independent prediction replay used the saved arrays.
2. The canonical blinded workbook is ready for distribution to two human coders. Each coder submits a separate copy. Save both original ratings before calculating agreement and adjudicating while blinded. Store ratings, raw text and the A/B key in the restricted team workspace.
3. Reviewer 1's P05 and response drafts use the same canonical metrics and distinguish the R3 Holm family, the R1 single test and the exploratory P04 results. Integrate the qualitative findings after the ratings and agreement are available.
4. The lead reviews and merges the canonical PR and checks the consolidated manuscript and responses. The PDF currently describes the status before the new human ratings.

Record the local replay and prior scientific outputs separately. The command ledger lists the actual runs, original failed verification probes and the 28 successful CPU test methods. [Command ledger and hashes](evidence/four_cell/reconciliation_commands.json) · [Main report](REPORT.md)
