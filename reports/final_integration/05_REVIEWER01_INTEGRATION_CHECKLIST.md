# 05 — Reviewer 01 Integration Checklist

**Audit Date:** 2026-12-06  
**Current Repository State for Reviewer 01:** `reports/reviewer01/` contains only `.gitkeep` (no committed R1 reports, scripts, manifests, or artifacts yet on `origin/main` or any remote `revision/reviewer01-*` branch).

---

## 1. Outstanding Deliverables Required from Reviewer 01

| Workstream Item | Deliverable | Current Status | Required for Camera-Ready? |
|---|---|---|---|
| **R1-P0-01 / P0-02** | Final `reports/reviewer01/REPORT.md`, `REPOSITORY_AUDIT.md`, `comparability_manifest.csv`, `commands.sh` (or `.ps1`) with actual exit codes and logs | **PENDING** (not yet in repo) | **YES (Blocking)** |
| **R1-P0-02** | Canonical `p02_rerun_20261127` prediction bundles (`C0`/`C1` seeds `42`, `1`, `7`: `probs_val.npy`, `probs_test.npy`, `targets_val.npy`, `targets_test.npy`, `val_sample_ids.npy`, `test_sample_ids.npy`, `thresholds.npy`, `metadata.json`, `checksums.json`, `contract.json`, `approval.json`, `execution_receipt.json`) | **PENDING** (lightweight `.npy` arrays missing from repo; total ~2–3 MB) | **YES (Blocking for independent replay)** |
| **R1-P0-02** | Frozen reference packet (`shared_contract.json` SHA-256 `935e845b...`, `pair_manifest.json`, `label_order.json`) | **PENDING** (currently breaks 3 post-merge R3 unit tests!) | **YES (Blocking)** |
| **R1-P0-02** | Missing 3 frozen R1 source scripts (`frozen_source/kaggle_runner.py`, `frozen_source/p02_logging.py`, `frozen_source/run_decisive_ablations.py`) + `input_manifest.json` + C0/C1 checkpoint storage location/hashes | **PENDING** (`input_audit.json` lines 504–517 documents absence) | **YES (Provenance transparency / external storage manifest)** |
| **R1-P0-03** | Final `emoji_coverage.csv`, `emoji_coverage.md` (covering codepoint vs. Unicode-sequence extraction, skin tones, variation selectors, ZWJ, OOV-only rows, and biased zero-projection verification) | **PENDING** (not yet in repo) | **YES (High priority)** |
| **R1-P0-04** | Final `subgroup_results.md`, `P04_results.json`, `P04_macro_f1_full_precision.csv`, original binary `.npy` masks (`emoji_present_unicode_mask.npy` SHA-256 `bd31ec0d...`, `emoji_absent_unicode_mask.npy` SHA-256 `fe8fd70c...`), and `row_masks.csv` | **PENDING** (mask hashes independently matched locally; source packet missing from repo) | **YES (High priority)** |
| **R1-P0-05** | Final Reviewer 1 response (`reviewer01_response_draft.md`), `literature_gap_matrix.md`, and `proposed_manuscript_edits.md` (addressing scientific novelty, integration vs. architecture, and non-significant branch gain) | **IN PROGRESS (Finalizing)** | **YES (Blocking for final manuscript & rebuttal)** |
| **R1-P1-06** | Blinded qualitative audit (human annotation records, pre-adjudication agreement, blinded adjudication) | **PENDING (See Section 3 below)** | **OPTIONAL — Must either complete properly on canonical `p02_rerun_20261127` or exclude from manuscript** |
| **R1-P2-07** | Additional control experiments (emoji removal / presence-only / factorial) | **DEFERRED (Out of scope)** | **NO — Do NOT launch GPU training** |

---

## 2. Mandatory Compatibility & Verification Checks Upon R1 Handoff

Before merging Reviewer 01's branch/PR or integrating P05/P06 into the manuscript, execute these exact gates:

1. **Contract & Split Hash Parity:**
   - Verify `shared_contract.json` canonical JSON SHA-256 equals `935e845bd2c586e39e16da89839eab6744e84009f983a67b24c112cd3b0a15e7`.
   - Verify all 6 canonical `C0`/`C1` runs carry `actual_contract_sha256 = a280f2a2222d2df3701475ce9d2e7b56bed84b9c15087faa18a297e45e7822c3`, prefix `R1V2-p02-rerun-20261127-`, `source_commit = 8cab79a1d673aa075c9d575180a3192e4c5705da`, and `model_revision = 196a62afad9cbe4f52a54aabad828b13f0eec59a`.
   - Confirm zero mixing of legacy Nov 26 seed-42 exports (`R1-C0-s42` / `R1-C1-s42`).
2. **Array & Threshold Parity:**
   - Re-run `scripts/r3_four_cell.py` and `scripts/r3_verify_four_cell.py` (December 2 versions) against the delivered `C0`/`C1` and `F7`/`F8` bundles and confirm exit code `0`, `C0 MF1-opt = 0.628078`, `C1 MF1-opt = 0.626445`, `C1-C0 = -0.001633`.
   - Confirm validation-only threshold refits match saved `thresholds.npy` identically.
3. **Checkpoint & Source Script Provenance Check:**
   - Record external Drive/Kaggle URLs + exact SHA-256 digests for all 6 `C0`/`C1` `.pt` checkpoints (matching `input_audit.json` hashes: `C0/42: 590b7249...`, `C0/1: ed0312e2...`, `C0/7: 04a87104...`, `C1/42: 3c82da4a...`, `C1/1: 2524daee...`, `C1/7: 499f4dfd...`).
   - Inspect delivered `kaggle_runner.py`, `p02_logging.py`, and `run_decisive_ablations.py` to confirm changes relative to the frozen seed-42 wrapper were logging-only (currently unverifiable).
4. **RNG & Multiplicity Alignment Check (P05):**
   - Ensure Reviewer 01's P05 response and manuscript edits adopt the **single unified primary statistical table** (`numpy.random.default_rng(42)`, 4-test Holm family: `C1-C0 MF1-opt p_holm=1.0000`, `C1-C0 mAP p_holm=0.4680`, `F8-F7 MF1-opt p_holm=1.0000`, `F8-F7 mAP p_holm=0.2112`), while clearly labeling R1's separate `RandomState(42)` single-test `p = 0.6766` and exploratory P04 subgroup raw p-values (`0.2888`, `0.4451`, `0.5301`, `0.7977`) so zero numerical contradictions appear between Reviewer 1's and Reviewer 3's responses.

---

## 3. P06 Blinded Qualitative Audit — Strict Verification Gate

**CRITICAL CAMPAIGN-MISMATCH FINDING:**
- Per `README_VI.md` (line 22), `FINAL_HANDOFF_CHECKLIST.md` (line 14), and `manuscript_consistency_audit.md` (line 12), the existing **24-case A/B blinded qualitative packet** was constructed from the **November 26 C0/C1 campaign**, NOT the canonical **November 27 `p02_rerun_20261127` campaign**.
- Furthermore, only an **AI-assisted draft** was returned for private review; **two independent human rating files, original file hashes, pre-adjudication inter-rater agreement (e.g., Cohen's/Fleiss' kappa or percent agreement), and blinded adjudication records do NOT exist yet**.

### Required Decision & Compliance Rules for P06
1. **Do NOT include any numbers or categories from the AI-assisted draft or from the Nov 26 packet as canonical `C0`/`C1` results in the manuscript.**
2. **If the research lead wishes to include P06 in the camera-ready paper:**
   - Regenerate a fresh blinded A/B disagreement packet strictly from the canonical `p02_rerun_20261127` `C0`/`C1` ensemble predictions (with recorded selection rule, anonymized system codes, and private key hash).
   - Collect **two independent human annotation files** before unblinding, archive their raw SHA-256 checksums, compute and report **pre-adjudication inter-rater agreement**, and record blinded adjudication outcomes.
   - Never fabricate human ratings or substitute LLM/AI assessments for human annotators.
3. **Recommended Pragmatic Option (Zero Risk, Zero Delay):** Because P06 is optional and AMI has moved to 2027, keep P06 **excluded** from the manuscript unless genuine two-rater human coding on the canonical `p02_rerun_20261127` predictions is completed and verified; otherwise retain the current honest exploratory framing in Section 6.6 and Limitations.

---

## 4. Integration Dependencies & Merge Order

1. **Dependency 1 (First):** Reconcile Reviewer 03's December 2 code/evidence into `main` AND add `shared_contract.json` (or self-contained test fixture) so `tests/` passes `28/28`.
2. **Dependency 2 (Second):** Retrieve lightweight `.npy` prediction bundles for `C0`/`C1` (`p02_rerun_20261127`) and `F7`/`F8` (`R3-F{7,8}-S{42,1,7}-A01`) and run end-to-end local replay (`r3_four_cell.py`, `r3_verify_four_cell.py`, `r3_verify_p04.py`).
3. **Dependency 3 (Third):** Merge Reviewer 01's P03/P04/P05 (and optional verified P06) PR into `main` without overwriting `reports/reviewer03/` or `artifacts/verified/`.
4. **Dependency 4 (Final):** Apply combined R1 + R3 manuscript edits (including mandatory Table 7 fix and Title revision), auto-generate Tables 1, 3, 4, 5, and 9 from the canonical JSON SSOT, recompile PDF, and run final visual + numerical QA.
