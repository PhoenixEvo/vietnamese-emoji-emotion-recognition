# EmoViS Reviewer #1 — Final handoff report

9 December 2026 · Internal project handoff

## Scope and status

P01–P04 quantitative evidence and the P05 manuscript and response drafts are ready for lead review. P06 sample provenance, workbook comparison, and adjudication are documented. The available ratings establish agreement between two workbooks, with the second reviewed from an AI-assisted draft. Completion of the independent-human annotation requirement remains unconfirmed. P07 is on hold.

## C0/C1 runs and checkpoint access

The six canonical runs are C0 and C1 with seeds 42, 1, and 7 from `p02-rerun-20261127`. All six checkpoint sizes and SHA-256 hashes matched the inventory. The archive hash and the presence and size of each checkpoint member were also verified. On 9 December the project owner confirmed that the recipient could open the archive on OneDrive.

| Storage item | Value |
| --- | --- |
| Path relative to the shared AMI project folder | `results/p02/artifacts/reviewer01/p02_rerun_20261127_results_20261127T133252876658Z.zip` |
| Size | 2,364,188,523 bytes |
| SHA-256 | `0ec23febd99f9c24daabd15b08cdc0bcf0d1dfbb2286e7b5ceb46e372a3cbeea` |

Use the inventory to locate each checkpoint by run ID or archive member. The bundle includes all six original JSON and YAML configuration pairs and the producer manifest. The smaller prediction archive contains the C0/C1 evidence for replay. [Checkpoint inventory](CHECKPOINTS.csv) · [Producer manifest](P02_PRODUCER_MANIFEST.json) · [Prediction replay archive](P02_C0_C1_rerun_for_Reviewer03.zip)

## Canonical results and P05

| Ensemble | Test Macro-F1 |
| --- | ---: |
| C0 | 0.628078 |
| C1 | 0.626445 |
| F7 | 0.624817 |
| F8 | 0.627096 |

The integrated C1−C0 Macro-F1 difference was −0.001633, with a 95% paired CI of [−0.009404, +0.006138], raw p = 0.682332, and Holm-adjusted p = 1.000000. All four integrated full-test intervals include zero. The R1 single-test P02 result uses a separate bootstrap random stream. P04 subgroup results are exploratory and use thresholds fitted on the full validation split. The revised P05 text and response preserve those conventions. The lead controls integration into the manuscript and approval of the response. [Canonical R3 PR](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/pull/2) · [Canonical tables](CANONICAL_RESULTS_PR2.xlsx) · [P04 evidence](P04_Reviewer03_tables_20261202.zip) · [P05 edits](P05_MANUSCRIPT_EDITS_PR2.md) · [Response](REVIEWER_RESPONSE_PR2.md)

## P06 sample and adjudication

The roster of 24 comments and 48 prediction sets was reproduced from the canonical C0/C1 ensembles with their frozen validation thresholds. The sample has 12 Unicode-emoji-present and 12 emoji-absent comments. The case data in both completed workbooks match the canonical blinded packet.

Before adjudication, the two workbooks matched on 40 of 48 primary codes (83.33%, Cohen’s κ = 0.773) and on both A/B rows in 18 of 24 cases. Eight disagreements across six cases were adjudicated. All eight saved decisions match the adjudication record. The independent-human annotation requirement remains open. The selected cases support a descriptive error analysis. [Adjudication record](P06/P06_KET_QUA_PHAN_XU.md) · [Sample provenance](P06_PROVENANCE.json) · [Coding guide](P06_CODING_GUIDE.md)

## Artifact access and receipt

The `P06/` folder is for the authorized project team and contains the two workbooks with comment text. The A/B model key is held separately. The frozen provenance records the packet at preparation time. The adjudication record documents the subsequent comparison and decisions. [Bundle checksums](SHA256SUMS.txt)

Checkpoint access has been confirmed by the project owner. Receipt and approval of this complete handoff remain to be recorded.
