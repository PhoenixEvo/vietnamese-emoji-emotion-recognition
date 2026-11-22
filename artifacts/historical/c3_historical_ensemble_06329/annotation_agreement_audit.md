# Annotation agreement and extended-data provenance audit

## Annotator agreement

No independent annotator-level label file was found. The extended CSV files and the
`dataset_V1.xlsx` workbook expose only `id`, `text`, and final `labels` columns. A
consensus label cannot be used to recompute Cohen's Kappa.

Therefore, **Kappa = 0.67 is unverifiable from repository artifacts**. Do not
reverse-engineer agreement. Remove the numeric claim from the main paper unless the
original independent annotator decisions are recovered.

## Provenance and permissions

Repository files found under `data/vigoemotions_extended`: `["dataset_V1.xlsx", "label_dict.json", "test.csv", "train.csv", "val.csv"]`.

These files do not verify collection dates, source-platform terms, collection method,
annotator provenance, or redistribution permission for the extended examples. The
original ViGoEmotions README also states that the dataset must not be redistributed;
that notice does not establish permission for the separately extended material.

Status: provenance, collection dates, platform terms, and redistribution permissions
for the extended data are **not verifiable from repository files**.
