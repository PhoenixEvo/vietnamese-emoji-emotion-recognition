# Reviewer 3 final handoff checklist

**7 December 2026 · Canonical evidence handoff**

This update follows [PR #1](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/pull/1), which merged the earlier four-cell analysis into main at *a56eacb07d8cf79c1f4d86a9bdfed03124769ac1*. Use this report and its manifests for the locked quantitative results. [Canonical four-cell report](FOUR_CELL.md) · [Manuscript values at full precision](evidence/four_cell/manuscript_metrics.json)

| Handoff item | Status | Evidence or remaining action |
| --- | --- | --- |
| R3-P0-01 Repository audit and shared contract | Complete | Audited source, dataset, label order, split hashes, runtime, loss and CLI. Original historical source and checkpoints remain limited as documented. [Repository audit](REPOSITORY_AUDIT.md) · [Loss audit](loss_semantics_audit.md) · [F7/F8 data](evidence/data_manifest.json) · [Runtime](evidence/environment_manifest.json) |
| R3-P0-02 Matched A3-family F8 | Complete within approved protocol | Three verified training seeds 42, 1 and 7. The original C3 training execution has unresolved provenance. [Run manifests and logs](evidence/run_provenance.json) |
| R3-P0-03 Matched F7 control | Complete | Three verified seeds with the same objective and text pipeline. F8–F7 results and prior replay hashes match. [Run provenance](evidence/run_provenance.json) |
| R3-P0-04 Canonical four-cell result | Complete | 12 predictions and threshold fits, four full-test contrasts with Holm, and the old seed-42 issue explained and replayed. R1's six checkpoint binaries remain outside this packet. [Input audit](evidence/four_cell/input_audit.json) · [Verification](evidence/four_cell/output_verification.json) |
| R3-P0-04 R1 subgroup exchange | Complete for current quantitative evidence | R1 P04 cites the exact R3 F7/F8 exchange ZIP. Both Unicode masks and all four canonical subgroup scores, CIs and raw p-values were independently reproduced. Exploratory subgroup rows have no combined Holm family. [P04 verification and per-label support](evidence/four_cell/p04_verification.json) |
| R3-P0-05 Consistency audit and manuscript numbers | Audit and values complete | Read-only checks confirmed that the current PDF and response letter reflect canonical C0/C1, the recomputed Holm values and exploratory P04. The lead verifies the applicable author/anonymous policy and approves the final draft. [Consistency audit](manuscript_consistency_audit.md) |
| R3-P1-06 Optional blinded qualitative audit | Pending human evidence | A 24-case A/B packet and private coding guide exist for the November 26 campaign. The AI-assisted draft has no status as a human rating. Two independent human files, original hashes, agreement, and blinded adjudication are unverified. Reviewer 1 must rebuild or verify case eligibility and both blinded prediction sets against P02 rerun `p02_rerun_20261127` before distribution. |
| R3-P2-07 Optional full factorial | Out of scope, not run | F3–F6 require an explicit new scope and budget. Current estimates describe the two within-objective branch-plus-fusion contrasts. |
| Canonical follow-up review and merge | Pending maintainer review | The scientific cross-file review and PDF visual check passed. The December 2 approval applied to the earlier PR. The maintainer reviews this update separately. |

## Reviewer 1 and Reviewer 3 closeout

1. Reviewer 1 supplies a restricted-access checkpoint link or storage locator for each of the six canonical C0/C1 runs, keyed by configuration, seed and run ID, with the expected SHA-256. Reviewer 3 verifies the mapping and hashes against the producer manifest and records which binaries were accessible. The prediction replay is already verified independently of checkpoint access.
2. Reviewer 1 prepares the 24-case blinded roster using the canonical C0/C1 ensemble predictions, matched sample IDs and frozen validation thresholds. Reviewer 3 checks campaign identity, roster selection and blinded prediction alignment. Two people code separately. Save both original ratings before calculating agreement and adjudicating while blinded. Store ratings, raw text and the A/B key in the restricted team workspace. Share aggregate counts and agreement in the handoff.
3. Reviewer 1 aligns P05 and the response with the canonical files linked above. Use the R3 four-test Holm family for the integrated table. Label the R1 single-test result and P04 exploratory subgroup p-values with their own conventions.
4. The lead approves the canonical PR and checks the consolidated manuscript and responses after the qualitative handoff. The PDF currently describes the status before the new human ratings.

Record the local replay and prior scientific outputs separately. The command ledger lists the actual runs, original failed verification probes and the 28 successful CPU test methods. [Command ledger and hashes](evidence/four_cell/reconciliation_commands.json) · [Main report](REPORT.md)
