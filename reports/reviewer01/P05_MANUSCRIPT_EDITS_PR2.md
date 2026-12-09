# P05 manuscript wording aligned with Reviewer 3 PR #2

Locations refer to the submitted `AMI2026/main.tex`. Quoted paragraphs are ready to incorporate in the consolidated manuscript. The integrated full-test tables follow PR #2. Tables from the submitted version need their own historical execution labels. [Canonical R3 statistics](CANONICAL_RESULTS_PR2.xlsx) · [Canonical R3 four-cell report](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/FOUR_CELL.md) · [Full-precision values](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/evidence/four_cell/manuscript_metrics.json)

## Abstract (line 37)

Replace the sequence of baseline, historical ensemble and sequential recovery scores with a compact account of the controlled comparison.

> We study whether a fixed Emoji2Vec branch adds predictive value when ViSoBERT already receives textual descriptions of emoji in Vietnamese social-media comments. On ViGoEmotions, we trained matched weighted-BCE systems with three seeds per condition and selected ensemble thresholds on validation data. Across 2,067 test comments, adding the branch changed Macro-F1 from 0.62808 to 0.62644 (difference −0.001633, 95% paired CI −0.009404 to +0.006138, raw p = 0.682332, Holm-adjusted p = 1.000000). The mAP difference was +0.003617 (95% paired CI −0.001464 to +0.008560, raw p = 0.155984, Holm-adjusted p = 0.467953). This evaluation quantifies the uncertainty in the incremental value of the branch under a shared text policy.

## Introduction (lines 42–43)

Replace the final motivation for a new architecture with the question the comparison can resolve.

> Converting an emoji into a Vietnamese description already gives the text encoder access to its meaning. An additional vector for the same symbol may supply information lost in that conversion, or it may duplicate information already available to the encoder. We test this by holding text preprocessing, data, loss and seed policy fixed while adding the explicit branch.

## Contributions (introduction, line 46)

Replace the current contribution paragraph.

> Our first contribution is a matched estimate of the change in recognition performance when a described-emoji baseline gains a fixed emoji branch and fusion head. Second, we trace raw Unicode input through character extraction and vocabulary lookup to measure how often the branch receives an embedding. Third, we report paired uncertainty for Macro-F1 and mAP, including an exploratory Macro-F1 analysis by Unicode emoji presence. Together these analyses show what evidence supports adding the branch on this benchmark.

## Related Work (lines 48–54)

Use the existing bibliography keys for these two replacement paragraphs.

> UIT-VSMEC established an earlier benchmark for emotion recognition in Vietnamese social-media text \cite{hoemc2020}. PhoBERT developed monolingual Vietnamese language models \cite{phobert2020}, and ViSoBERT extended domain-specific pretraining to Vietnamese social media \cite{visobert2023}. On the finer-grained ViGoEmotions task, the benchmark authors found that ViSoBERT performed best with emoji preserved among the preprocessing conditions they evaluated \cite{vigoemotion2026}. Our matched comparison holds the description-based text policy fixed to ask what an additional input contributes.

> Emoji2Vec derives a representation for each symbol from its Unicode description \cite{eisner2016}. DeepMoji uses emoji prediction as distant supervision for learning representations of text \cite{felbo2017}. EmoViS uses the former as a fixed lookup alongside ViSoBERT. Its value in this setting is an empirical question because the lookup vocabulary and the text encoder cover different aspects of the raw input.

## Discussion (lines 324–327 and 339–349)

Replace the interpretation of the branch effect. Keep the historical system score in the historical results section.

> The additional branch changed full-test Macro-F1 by −0.001633 (95% paired CI −0.009404 to +0.006138, raw p = 0.682332, Holm-adjusted p = 1.000000). The mAP change was +0.003617 (95% paired CI −0.001464 to +0.008560, raw p = 0.155984, Holm-adjusted p = 0.467953). Among the 536 test comments containing a Unicode emoji sequence, the Macro-F1 difference was +0.01116 (95% interval −0.00997 to +0.03172). Among the other 1,531 comments, it was −0.00347 (95% interval −0.01251 to +0.00547). Both subgroup intervals include zero. These exploratory intervals reflect variation across test comments for the fitted ensembles. The comparison includes the trainable projection and fusion layers, so the fixed vectors’ contribution alone remains unidentified.

For the reproducibility paragraph, add: “We verified checkpoints, epoch histories, ordered predictions and validation-selected thresholds for all six runs in the matched rerun.” [Canonical R3 four-cell report](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/FOUR_CELL.md) · [Full-precision values](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/evidence/four_cell/manuscript_metrics.json) · [Checkpoint inventory](CHECKPOINTS.csv)

## Two consistency edits supported by the coverage audit

- **Dataset table, lines 65–70.** For a column labeled “Comments with a Unicode emoji sequence (%)”, use **24.86 / 24.59 / 25.93** for train, validation and test. Add a caption sentence specifying whole-sequence detection on raw text with `emoji.emoji_list` version 2.15.0. If the column is intended to describe the branch’s character extractor, label it accordingly and use **24.52 / 24.15 / 25.59**. The existing test value of 26.03% was not reproduced by either definition. [P04 verification](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/evidence/four_cell/p04_verification.json)
- **Explicit Emoji Branch, lines 91–101, and design rationale, lines 131–134.** Replace the in-vocabulary-only average with the executed rule. “Let \(e_1,\ldots,e_m\) be the extracted codepoint occurrences in the raw comment, including repetitions. Assign each occurrence its stored vector when available and the zero vector otherwise. For \(m>0\), average these \(m\) vectors. For \(m=0\), use the zero vector.” Repetitions can change the mean of a mixture of symbols. An all-zero input produced a nonzero projected representation in each trained C1 checkpoint. [Implementation audit](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/manuscript_consistency_audit.md)

## Results and table notes for consolidation

Use the Ensemble, R3 Full test and P04 Unicode exploratory sheets in the workbook for the integrated tables. Report tuned scores with frozen full-validation thresholds. The paired full-test analysis used 10,000 resamples of the 2,067 test comments. Holm correction covers both metrics in the two within-objective contrasts. State that the percentile intervals are marginal.

> Under ASL+CB, adding the same branch and fusion capacity changed Macro-F1 by +0.002279 (95% paired CI −0.006520 to +0.011280, raw p = 0.622338, Holm-adjusted p = 1.000000) and mAP by −0.005871 (95% paired CI −0.011717 to +0.000194, raw p = 0.052795, Holm-adjusted p = 0.211179). Both full-test intervals included zero. Comparing the weighted-BCE and ASL+CB cells combines changes in the training objective and weighting.

> In the exploratory Macro-F1 analysis, F8−F7 was +0.005598 (95% paired CI −0.011816 to +0.022484, raw p = 0.530147) for emoji-present comments and +0.001408 (95% paired CI −0.009537 to +0.012606, raw p = 0.797720) for emoji-absent comments. Use raw p-values for all four subgroup rows. The analysis estimates effects within each subgroup. A subgroup interaction would require a separate test.

If citing R1 P02 for reproducibility, identify its separate single-test random stream and report p = 0.676632, CI [−0.009254, +0.006262], for C1−C0 Macro-F1. Describe 0.6329 as the historical C3 Macro-F1. Keep the later 4A-A3 mAP lineage distinct when citing 0.6875. The 24-case canonical P06 packet was verified. The project team compared two completed workbooks and recorded eight adjudications. The second workbook was reviewed from an AI-assisted draft. The 40/48 pre-adjudication match and Cohen?s ? of 0.773 describe agreement between these workbooks. Independent human annotation remains unconfirmed. [Canonical R3 statistics](CANONICAL_RESULTS_PR2.xlsx) · [Canonical R3 four-cell report](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/FOUR_CELL.md) · [Full-precision values](https://github.com/PhoenixEvo/vietnamese-emoji-emotion-recognition/blob/b57445b54d45f14cc407e5e9071ce33f337e9724/reports/reviewer03/evidence/four_cell/manuscript_metrics.json)
