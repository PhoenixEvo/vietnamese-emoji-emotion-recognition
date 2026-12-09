# Final Integration Readiness Assessment

> **December 9, 2026 Consolidation Update — Revised Classification: `READY WITH LIMITATIONS` (AMI Camera-Ready Submission)**
>
> All five blocking items from the December 6 audit have been resolved on branch `fix/r3-dec2-reconciliation` (synced to `origin/main` at `777ec4f`, which merged Reviewer 03 PR #2 including Dec 7 commit `5a6e799`):
> 1. **PR #2 Canonical Evidence Synced:** `origin/main` (`777ec4f`) contains all 32 canonical Dec 2/Dec 7 Reviewer 03 files; local branch is cleanly synced with zero stale diffs.
> 2. **Portable Test Suite Fixed:** `tests/test_r3_staging.py` and `tests/test_r3_training.py` fixed for fresh checkouts and Windows (`USE_TF=0`), passing `27 passed, 1 skipped, 0 failed, 0 errors` (`test_both_rows_package_and_verify_offline_and_reject_wrong_receipts` cleanly skipped when off-repo `shared_contract.json` SHA-256 `935e845b...` is absent).
> 3. **Reviewer 01 Handoff Verified & Integrated (`2026-12-09`):** `EmoViS_Reviewer01_Handoff_20261209.zip` verified (`27/27` SHA-256 matches, `0` ZIP-vs-folder diffs). All six canonical `C0`/`C1` runs (`p02_rerun_20261127`) and ensembles were independently replayed directly from raw `.npy` arrays inside `P02_C0_C1_rerun_for_Reviewer03.zip` (`C0=0.628078`, `C1=0.626445`, `dMF1=-0.001633`, `dmAP=+0.003617`, `p_diff=0.0`, `th_diff<=2.9e-8`). Public-safe metadata (`22` files including `CHECKPOINTS.csv`, `P02_PRODUCER_MANIFEST.json`, `P05_MANUSCRIPT_EDITS_PR2.md`, `REVIEWER_RESPONSE_PR2.md`, `P06_PROVENANCE.json`, `P06_CODING_GUIDE.md`, `P06_KET_QUA_PHAN_XU.md`, and 6 JSON/YAML config pairs) integrated under `reports/reviewer01/` (keeping raw comment `.xlsx` workbooks and heavy `.zip` archives outside Git).
> 4. **Camera-Ready Manuscript & Unified Responses Finalized:** `manuscript/AMI2027/main.tex` and `main.pdf` updated with full AMI author metadata, R1 P05 three-point empirical framing, independently verified `424/529` in-vocabulary Emoji2Vec test comment count (`700/960` occurrences), corrected Table 7 (`Val MF1-opt` / `Test MF1-opt` / recomputed `Test MF1-0.5`), verified C0/C1 checkpoint inventory disclosure, and an honest descriptive framing of the 24-case canonical blinded P06 audit (`40/48 = 83.33%`, Cohen's kappa `0.773`, `8/8` adjudicated). Unified point-by-point response for both Reviewer #1 and Reviewer #3 saved at `manuscript/AMI2027/Reviewer_Responses_Final.md`. All 6 quantitative tables are auto-generated from `reports/final_integration/canonical_manuscript_metrics.json` via `scripts/render_manuscript_tables.py`.
>
> **Remaining Non-Blocking Limitations (Transparently Disclosed in Manuscript Section 8):**
> - P06's second workbook originated from an AI-assisted draft (not strictly independent two-human annotation) and per-model unblinded error rates are not reported; framed strictly as a descriptive blinded error analysis.
> - Three external C0/C1 training-wrapper/logging scripts and heavy off-Git archives (`2.36 GB` OneDrive C0/C1 checkpoint archive, raw F7/F8 `.npy` bundles, and `shared_contract.json` `935e845b...`) remain outside the public Git repository.
> - Individual ASL vs. CB contributions remain unfactorized (`P07` deferred by project scope decision).

---

## Original December 6, 2026 Post-Merge Audit Record

**Audit Date:** 2026-12-06  
**Audited Repository HEAD:** `a56eacb` (`main`)  
**Audited Handoff Archive:** `C:\Users\Admin\Downloads\EmoViS_R3_handoff_submit.zip` (`9ba010089178...`)  
**Overall Readiness Classification:** **`BLOCKED`** *(for immediate camera-ready freeze / public repository release; ready to unblock cleanly in 4 well-scoped steps once approved).*

---

## 1. Executive Summary

We completed a non-destructive post-merge audit of `main` (`a56eacb`), independently verified `EmoViS_R3_handoff_submit.zip` and its nested archives, checked all 12 canonical run manifests (`C0`, `C1`, `F7`, `F8`), verified emoji coverage and Unicode subgroup masks directly against `data/vigoemotions/test.csv`, reconciled historical experiments, and audited the revised LaTeX source (`main.tex`), compiled 13-page PDF (`EmoViS_Reviewer3_revised.pdf`), and `Reviewer3_response.md`.

While Reviewer 03's December 2 scientific reconciliation (`R3-FINAL-RECONCILE`) is internally consistent (`47/47` evidence hashes match, all arithmetic and Holm-Bonferroni p-values verify to machine precision, and the primary matched framing avoids overclaiming), **five concrete blocking gaps** currently prevent a clean camera-ready integration or repository freeze:

1. **Stale Merged `main` Branch (`a56eacb`):** Contains the **superseded Nov 30 mixed-seed `four_cell` outputs** (`C1-C0 = -0.003785`, `p_holm = 0.6377`), missing `19` files and diverging on `13` files relative to the December 2 handoff (`C1-C0 = -0.001633`, `p_holm = 1.0000`).
2. **Broken Post-Merge Test Suite (`25/28` with `USE_TF=0`; `20/22` default):** `tests/test_r3_staging.py` and `tests/test_r3_training.py` fail with `FileNotFoundError` because they hard-depend on an untracked external sibling file `../Reviewer03_C0_C1_seed42_20261127/shared_contract.json` (and `test_r3_training.py` crashes on Windows TensorFlow import without `USE_TF=0`).
3. **Missing Raw Canonical Prediction Bundles (`.npy`):** None of the 12 canonical `C0`/`C1`/`F7`/`F8` `.npy` prediction arrays are present in the repository or handoff ZIP, blocking independent local raw-array replay (`r3_four_cell.py`, `r3_evaluate.py`, `r3_verify_p04.py`).
4. **Factual Column-Mislabeling Bug in Manuscript Table 7 (`main.tex` p. 8 & `Reviewer3_response.md` Item 6):** Direct verification against `artifacts/historical/auxiliary_single_seed/c4_losses/C4_summary.csv` and `test_probs.npy` proves Table 7 prints **Validation tuned MF1 (`0.6435`)** under header `MF1-opt` and **Test tuned MF1 (`0.6168`)** under header `MF1-0.5` (whereas actual Test `MF1@0.5` is `0.6151` for Weighted BCE and `0.6179` for ZLPR).
5. **Pending Reviewer 01 Deliverables (P05 & P06 Decision):** `reports/reviewer01/` is still empty (only `.gitkeep`), P05 novelty/response text is being finalized, and P06's 24-case packet targets the superseded Nov 26 campaign with no verified two-rater human annotations.

---

## 2. Overall Readiness Assessment: `BLOCKED`

| Dimension | Status | Evidence |
|---|---|---|
| Git / PR Sync (`main` vs. Dec 2 Handoff) | **BLOCKED** | All 10 `four_cell/` files on `main` match `four_cell_superseded_20261130/` LF-byte-for-byte. |
| Automated Test Suite (`tests/`) | **BLOCKED** | `3/28` tests fail (`FileNotFoundError` on external `../Reviewer03_C0_C1_seed42_20261127/shared_contract.json`). |
| Local Prediction-Level Replay (12 canonical runs) | **BLOCKED** | Raw `.npy` bundles absent locally; only manifest/arithmetic/Holm/code checks verified locally. |
| Dataset, Emoji Coverage & Subgroup Masks | **READY** | `emovis_cli.py validate-data` passed; both `bool` `.npy` mask hashes (`bd31ec0d...`, `fe8fd70c...`) and all `28 + 28` label supports match `p04_verification.json` identically. |
| Manuscript Numerical & Framing Accuracy | **BLOCKED** | Table 7 column swap (`Val MF1` / `Test MF1` printed as `MF1-opt` / `MF1-0.5`); `"Loss Design"` title over-scoped; `MulSupCon` cutoff ambiguity; R1 P05 pending. |
| Reviewer 01 Integration | **BLOCKED (PENDING)** | Awaiting R1 P05 response/edits, R1 lightweight `.npy` prediction bundles + `shared_contract.json` + 3 missing source scripts, and P06 include/exclude decision. |

---

## 3. Completed Checks (Passed Locally)

- Fast-forward synced local `main` cleanly (`8cab79a -> a56eacb`) preserving user edits in `notebooks/C4_Loss_Comparison.ipynb` and `notebooks/C6a_MulSupCon.ipynb`.
- Verified `5/6` top-level handoff files against `SHA256.json` and `47/47` canonical evidence files against `package_sha256.json`.
- Verified `configs/canonical/f7_r3_matched.yaml`, `f8_r3_matched.yaml`, `src/c3_clean/losses.py`, `scripts/run_decisive_ablations.py`, `scripts/r3_kaggle_entry.py` LF hashes against `run_provenance.json`, and confirmed `src/r3_training.py` and `scripts/r3_train.py` differ solely by 1 stripped trailing newline.
- Independently verified all `4` cell seed means and sample SDs (`0.0` diff), all `4` primary ensemble deltas (`<1.6e-16`), all `4` Holm-Bonferroni p-values (`0.0` diff), all `4` subgroup deltas (`<8e-17`), and `beta=0.999` CB positive weights (`0.638296–1.280398`, `max/min = 2.006`).
- Audited `scripts/r3_evaluate.py` and `scripts/r3_verify_p04.py`: verified centered two-sided bootstrap formula, `default_rng(42)` vs. `RandomState(42)` conventions, and validation-only frozen thresholds.
- Executed `scripts/emovis_cli.py validate-data` (PASSED) and `compute-metrics` on Historical C3 (`0.632941 / 0.630884 / 0.648576 / 0.687815`) and 4A-A3 (`0.636837 / 0.610466 / 0.651855 / 0.687507`).
- Independently reproduced `529/2,067` (`25.59%`), `700/960` (`72.92%`), `536/2,067` (`25.93%`), `1,531` non-emoji, exact `7` diverging IDs, exact `bool` `.npy` mask SHA-256 digests, and all `28 + 28` subgroup label supports.
- Visually inspected all 13 pages of `EmoViS_Reviewer3_revised.pdf` and `figures/fig_architecture.pdf` against `main.tex`, `references.bib`, `Reviewer3_response.md`, and original `../AMI2026/main.tex`.

---

## 4. Failed Checks

1. **Top-level `SHA256.json` check:** `BAO_CAO_NGAN.txt` (`d29ce2b3c430...`) is declared in `SHA256.json` but **MISSING** from `EmoViS_R3_handoff_submit.zip` and `../EmoViS_R3_ban_giao_20261202/`.
2. **Post-merge `main` vs. Dec 2 evidence parity check:** **FAILED** (`19` files missing in repo, `13` files differ in content; `reports/reviewer03/evidence/four_cell/` contains superseded Nov 30 data).
3. **Post-merge unit test suite (`python -m unittest discover -s tests -p "test_*.py" -v`):**
   - Default env: **FAILED** (`22 tests`, `1 failure`, `1 error` due to TF/`ml_dtypes` import + missing `shared_contract.json`).
   - With `USE_TF=0 TRANSFORMERS_NO_TF=1`: **FAILED** (`28 tests`, `1 failure`, `2 errors` due to missing `../Reviewer03_C0_C1_seed42_20261127/shared_contract.json`).
4. **Local raw prediction replay for C0/C1/F7/F8:** **BLOCKED / NOT EXECUTABLE** (`.npy` prediction bundles absent from repo and handoff ZIP).
5. **Manuscript Table 7 provenance check:** **FAILED** (`Val MF1` and `Test MF1` from `C4_summary.csv` are mislabeled as `MF1-opt` and `MF1-0.5` in `main.tex`, PDF p. 8, and `Reviewer3_response.md` Item 6).

---

## 5. Blocking Issues

| ID | Blocking Issue | Owner | Unblock Criterion |
|---|---|---|---|
| `BLK-1` | Merged `main` (`a56eacb`) holds superseded Nov 30 `four_cell` evidence & stale scripts | Research Lead / R3 | Apply Dec 2 canonical files (`19` missing + `13` updated) in a reconciliation PR |
| `BLK-2` | `tests/` fails (`3/28`) on clean checkouts due to missing `../Reviewer03_C0_C1_seed42_20261127/shared_contract.json` (+ TF import crash on Windows) | Research Lead / R3 | Commit `shared_contract.json` (or portable contract fixture) into repo + guard TF import in `test_r3_training.py`; verify `28/28` pass |
| `BLK-3` | Raw `.npy` prediction arrays for `C0`/`C1` (`p02_rerun_20261127`) and `F7`/`F8` absent from repo & handoff ZIP | R1 + R3 | Retrieve lightweight `.npy` bundles (~5 MB total, excluding `.pt`), store under canonical `artifacts/matched/`, and run local replay (`r3_four_cell.py`, `r3_verify_four_cell.py`, `r3_verify_p04.py`) |
| `BLK-4` | Table 7 (`main.tex`, PDF p. 8, `Reviewer3_response.md` Item 6) mislabels `Val MF1` (`0.6435`) and `Test MF1` (`0.6168`) as `MF1-opt` and `MF1-0.5` | Research Lead | Correct Table 7 headers/caption and `Reviewer3_response.md` Item 6 (or move corrected Table 7 to supplementary) |
| `BLK-5` | Reviewer 01 P05 response/novelty edits and P06 disposition pending | Reviewer 01 / Lead | Deliver P05 files into `reports/reviewer01/` and formally decide P06 (exclude vs. rerun blinded human coding on `p02_rerun_20261127`) |

---

## 6. Non-Blocking Limitations (Document Honestly in Manuscript & Repo)

- **C0/C1 `.pt` checkpoints unavailable locally or to R3:** Record external Google Drive / Kaggle storage links and SHA-256 digests (`input_audit.json`); keep Section 8's distinction between prediction-level and checkpoint-level verification.
- **Historical C3 `.pt` checkpoints & original Table 4 cells (`0.6214`, `0.6550`) unresolved:** Already honestly disclosed in Section 6.2.
- **TACO diagnostic (`15.28%`) unresolved:** Already caveated in Section 6.4; do not derive scientific claims from TACO.
- **Four-cell design leaves separate ASL vs. CB effects and factorial interactions unresolved:** Properly stated throughout; P07 remains deferred.
- **Dual bootstrap RNGs (`default_rng(42)` full-test vs. `RandomState(42)` exploratory subgroups):** Transparently documented in Sections 5 and 6.6.
- **Missing `BAO_CAO_NGAN.txt` in `SHA256.json`:** Housekeeping mismatch in top-level handoff manifest; regenerate `SHA256.json` for final archival package.

---

## 7. Recommended Manuscript Changes (Prioritized)

1. **Fix Table 7 (`main.tex` lines 253–272) & `Reviewer3_response.md` Item 6 (MANDATORY):** Change column headers from `MF1-opt | MF1-0.5` to `Val MF1-opt | Test MF1-opt` (optionally adding recomputed `Test MF1@0.5`), and explain that `0.6435` was validation MF1 while test MF1 was `0.6168`.
2. **Refine Title & Running Head (HIGH):** Replace `"and Loss Design"` with scope-accurate phrasing (e.g., *"EmoViS: A Controlled Study of Emoji2Vec Fusion under Weighted-BCE and Asymmetric Objectives..."* or *"EmoViS: A Controlled Empirical Study of Emoji Handling..."*).
3. **Clarify `MulSupCon` metric cutoff (`Section 6.4`):** Specify `0.5708` is `MF1@0.5`.
4. **Report Minimum Subgroup Support (`Section 6.6`):** State `min = 8` positives (`curiosity`, `neutral`) in `n = 536` emoji-present and `min = 38` (`relief`) in `n = 1,531` emoji-absent.
5. **Disclose Absent R1 Wrapper Source Scripts (`Section 8`)** if not recovered before freeze, and clarify `A0` stale vs. verified seed scores if Table 6 remains in main text.
6. **Integrate Reviewer 01 P05** (novelty framing, related work, response letter) and apply Lead decision on author anonymity (`\EmoViSNamedAuthors`) for AMI 2027.
7. **Optional Polish:** Add `uitnlp/visobert` revision SHA & `use_fast=False` to Table 2; update `fig_architecture.pdf` (`codepoints` + `all-OOV zero` note); trim speculative edge/on-device wording in Section 7.2; move historical Tables 6–8 to supplementary if AMI permits.

---

## 8. Remaining Reviewer 01 Dependencies

- `reports/reviewer01/{REPORT.md,REPOSITORY_AUDIT.md,commands.sh,comparability_manifest.csv,emoji_coverage.md,subgroup_results.md,literature_gap_matrix.md,reviewer01_response_draft.md,proposed_manuscript_edits.md}`
- Lightweight `C0`/`C1` (`p02_rerun_20261127`) `.npy` prediction bundles + frozen `shared_contract.json` (`935e845b...`) + `P04_results.json` / `row_masks.csv`
- Missing 3 frozen R1 scripts (`kaggle_runner.py`, `p02_logging.py`, `run_decisive_ablations.py`) + C0/C1 `.pt` external storage manifest
- Lead decision on P06 (recommended: exclude unless two independent humans code a fresh canonical `p02_rerun_20261127` blinded packet)

---

## 9. Proposed Final Canonical Repository Layout & Single Source of Truth (Task I)

### 9.1 Recommended Canonical Locations

| Artifact Type | Proposed Canonical Path |
|---|---|
| Training & evaluation YAML configs | `configs/canonical/` (`c0_text_wbce.yaml`, `c1_emoji2vec_wbce.yaml`, `c2_raw_unicode_wbce.yaml`, `f7_r3_matched.yaml`, `f8_r3_matched.yaml`, `b_a3_emovis_asl_cb.yaml`, `4a_a3_emovis_asl_cb_historical.yaml`) |
| Shared contract & frozen reference metadata | `configs/contracts/shared_contract_20261127.json`, `configs/contracts/pair_manifest.json`, `configs/contracts/label_order.json` |
| Evaluation & verification CLI code | `scripts/emovis_cli.py` (general audit/metrics) + `scripts/r3_{evaluate,four_cell,verify_four_cell,verify_p04}.py` (matched 4-cell & P04 suite) |
| Matched lightweight `.npy` prediction bundles (no `.pt`) | `artifacts/matched/{C0,C1,F7,F8}/{seed_42,seed_1,seed_7,ensemble}/` (`.pt` stored externally on Google Drive/Kaggle and indexed by SHA-256 manifest) |
| Historical & verified legacy artifacts | `artifacts/verified/` (4A A0–A3), `artifacts/historical/` (C3 `0.6329`, legacy reports, single-seed auxiliaries), `artifacts/quarantine/` (local ignored) |
| Reviewer reports & evidence | `reports/reviewer01/`, `reports/reviewer03/` (updated to Dec 2 canonical + `four_cell_superseded_20261130/`), `reports/final_integration/` |
| **Single Source of Truth (SSOT) for manuscript numbers** | `reports/final_integration/canonical_manuscript_metrics.json` (synced from `reports/reviewer03/evidence/four_cell/manuscript_metrics.json` + verified `data_validation_report.json`) |
| Auto-generated LaTeX tables | `manuscript/tables_generated/tab_{data,main,paired,seed,subgroup}.tex` generated by a small deterministic script (`scripts/render_manuscript_tables.py`) directly from `canonical_manuscript_metrics.json` |
| Official LaTeX manuscript source | `manuscript/AMI2027/` (tracked cleanly in Git after lead approval, replacing out-of-repo `../AMI2026/` drift) |

### 9.2 Safe Merge & Integration Strategy

1. **Branch 1 (`fix/r3-dec2-reconciliation`):** Sync the 32 missing/updated Dec 2 files from `EmoViS_R3_canonical_evidence_20261202.zip`, commit `configs/contracts/shared_contract_20261127.json` (once retrieved from R1/R3), make `tests/test_r3_staging.py` and `tests/test_r3_training.py` portable (`USE_TF=0` safe + repo-internal contract fixture), and verify `28/28` tests pass cleanly before merging to `main`.
2. **Branch 2 (`feat/matched-predictions-replay`):** Add lightweight `.npy` arrays for `C0`/`C1` (`p02_rerun_20261127`) and `F7`/`F8` under `artifacts/matched/` (~5 MB total; `.pt` remains gitignored + Drive-indexed) and execute independent local replay of `r3_four_cell.py`, `r3_verify_four_cell.py`, and `r3_verify_p04.py`.
3. **Branch 3 (`feat/reviewer01-integration`):** Merge Reviewer 01's P03/P04/P05 (and optional verified P06) deliverables into `reports/reviewer01/` and verify zero numerical divergence against `canonical_manuscript_metrics.json`.
4. **Branch 4 (`manuscript/camera-ready-integration`):** Import `manuscript/AMI2027/`, wire auto-generated LaTeX tables, apply approved Table 7 + Title + R1 P05 + R3 edits, compile PDF, verify zero warnings/mismatches, and tag the camera-ready release.

---

## 10. Exact Next Actions Requiring Research-Lead Approval

1. **Approve Branch 1 (`fix/r3-dec2-reconciliation`):** Authorize syncing the December 2 canonical R3 files into `main` (replacing the stale Nov 30 `four_cell/` snapshot while archiving `four_cell_superseded_20261130/`) and patching `test_r3_staging.py` / `test_r3_training.py` so `unittest discover` passes cleanly (`28/28`) on clean checkouts.
2. **Provide External Prediction Bundles for Local Replay:** Share (via Drive/local path) `Reviewer03_C0_C1_seed42_20261127`, `P02_R3_discrepancy_evidence_20261202`, `P04_Reviewer03_tables_20261202`, and the 6 `F7`/`F8` `.npy` bundles so we can execute independent local raw-array replay before freezing `canonical_manuscript_metrics.json`.
3. **Approve Manuscript Corrections:** Confirm (a) fixing Table 7 (`Val MF1-opt` / `Test MF1-opt`) & `Reviewer3_response.md` Item 6, (b) revising the `"Loss Design"` title phrase, and (c) whether to keep historical Tables 6–8 in main text or move them to supplementary material.
4. **Decide P06 Scope & AMI 2027 Anonymity Mode:** Confirm whether P06 will be excluded from the manuscript (recommended unless two independent humans annotate a fresh `p02_rerun_20261127` blinded packet) and whether the next submission stage requires anonymous or named authors.
5. **Receive Reviewer 01 Final P05 Handoff:** Once R1 delivers `reports/reviewer01/` + P05 edits, proceed directly to Branch 3 and Branch 4 integration.
