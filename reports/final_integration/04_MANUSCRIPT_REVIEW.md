# 04 — Manuscript Consistency Review

**Audit Date:** 2026-12-06  
**Sources Compared:**
- Original submitted manuscript: `../AMI2026/main.tex` (`38,113` bytes) & `../AMI2026/EmoViS-Public-reviews.md`
- Revised LaTeX source: `EmoViS_LaTeX_source.zip::AMI2026/main.tex` (`30,291` bytes), `references.bib` (`7,858` bytes), `figures/fig_architecture.pdf` (`506,383` bytes)
- Revised compiled PDF: `EmoViS_Reviewer3_revised.pdf` (`13` pages, SHA-256 `e6fa51c58ac3...`)
- Reviewer 3 response letter: `Reviewer3_response.md` (SHA-256 `6127d2ec1df5...`)
- Canonical evidence: `EmoViS_R3_canonical_evidence_20261202.zip::reports/reviewer03/evidence/four_cell/manuscript_metrics.json` & local repository artifacts (`artifacts/historical/`, `artifacts/verified/`).

No manuscript files were edited during this audit.

---

## 1. Scientific Integrity & Overclaiming Guardrail Audit

| Guardrail Requirement | Observed Status in Revised Draft | Evidence in `main.tex` / PDF |
|---|---|---|
| No claim of statistically significant branch benefit | **PASS** | Abstract (p. 1), §6.1 (p. 7), §6.6 (p. 10), §7.1 (p. 10), §9 (p. 11) all explicitly state every 95% CI includes zero and all adjusted/raw `p > 0.05`. |
| No claim of statistical equivalence from `p > 0.05` | **PASS** | Uses *"leave the direction of the branch effect uncertain"* and *"leave the utility of this branch uncertain"*; never claims equivalence. |
| No independent ASL vs. CB attribution from 4-cell design | **PASS** | Explicitly notes in Abstract, §7.1, and §9 that ASL and CB vary jointly across the two pairs so individual contributions remain unresolved. |
| No confirmed subgroup or factorial interaction claim | **PASS** | §6.6 (p. 10) and §7.1 (p. 10) explicitly state subgroup point differences do not establish an interaction and that a direct interaction test was not run. |
| No claim of complete training reproducibility without evidence | **PARTIAL PASS** | §8 (p. 11) distinguishes F7/F8 checkpoint verification from C0/C1 prediction-only verification, **but** omits that R1's 3 wrapper/logging scripts were absent (`input_audit.json` line 523) and that the public merged repo (`a56eacb`) still lacks the Dec 2 evidence and `.npy` bundles. |
| **Title phrase `"Loss Design"` supported by 4-cell study?** | **FAIL / OVER-SCOPED** | See Section 2.1 below. |

---

## 2. Section-by-Section Audit

### 2.1 Title, Running Head & Framing (`main.tex` lines 23–25, PDF p. 1)
- **Current Title:** *"EmoViS: A Controlled Study of Emoji Handling and Loss Design for Vietnamese Multi-Label Emotion Recognition"* (`\titlerunning{EmoViS: Emoji Handling and Loss Design}`).
- **Critique (MAJOR):** Although Reviewer 3 originally suggested this phrasing, the completed matched experiment tests only **four cells** (`C0`/`C1` under Weighted BCE; `F7`/`F8` under ASL+CB). Because ASL focusing and CB reweighting change **jointly** and no paired statistical test compares objectives across pairs (and the 7-loss comparison in Table 7 is a single-seed exploratory historical run with a major column-header bug), **"Loss Design" overstates what the matched design actually evaluates**.
- **Recommended Title Options:**
  1. *"EmoViS: A Controlled Study of Emoji2Vec Fusion under Weighted-BCE and Asymmetric Objectives for Vietnamese Multi-Label Emotion Recognition"*
  2. *"EmoViS: A Controlled Empirical Study of Emoji Handling for Vietnamese Multi-Label Emotion Recognition"*

### 2.2 Abstract & Research Contributions (`main.tex` lines 44–55, PDF pp. 1–2)
- All numbers in Abstract (`2,067` comments; `0.6281` -> `0.6264` under WBCE; `0.6248` -> `0.6271` under ASL+CB; all CIs include zero; none significant after Holm) match `manuscript_metrics.json` accurately.
- **Note for Reviewer 01 Integration:** Reviewer 1 explicitly asked *"What is the precise scientific novelty of EmoViS beyond concatenating ViSoBERT and fixed Emoji2Vec features?"* The revised Introduction (`lines 49–55`) addresses Reviewer 3's framing well, but still awaits Reviewer 01's P05 contribution/novelty positioning statement and related-work synthesis.

### 2.3 Related Work (`main.tex` lines 56–65, PDF p. 2)
- Concise and properly cites `vigoemotion2026`, `visobert2023`, `phobert2020`, `conneau2020xlmr`, `hoemc2020`, `novak2015emojisentiment`, `eisner2016`, `felbo2017`, `lin2017focal`, `cao2019ldam`, `cui2019classbalanced`, `wu2020dbloss`, `ridnik2021asl`, `liang2021rdrop`, `taco2025`, `zhang2024mulsupcont`.
- Pending Reviewer 01's P05 literature-gap updates before final freeze.

### 2.4 Dataset & Table 1 (`main.tex` lines 66–86, PDF pp. 2–3)
- Table 1 counts (`16,531` / `2,066` / `2,067`; positives `31,545` / `3,958` / `3,942`; emoji codepoint `%`: `24.52%`, `24.15%`, `25.59%`) are **100% verified** by `emovis_cli.py validate-data`.
- Duplicate test-label provenance (`you002641`, label `12`) is accurately summarized without altering binary positives (`3,942`).

### 2.5 Method, Equation (3), OOV Handling, ASL+CB & Figure 1 (`main.tex` lines 87–144, PDF pp. 3–5)
- **Equation (3) (`eq:emoji-mean`, PDF p. 3):** Both summation and normalization (`1/n`) render clearly in PDF p. 3; prose accurately states repeated codepoint occurrences are retained and OOV occurrences contribute zero vectors while remaining in denominator `n`.
- **Equation (4) & Figure 1 (`figures/fig_architecture.pdf`, PDF p. 4):**
  - Equation (4) (`LayerNorm(GELU(W_e v_e + b_e))`) matches the matched `C1`/`F8` architecture (`linear_gelu_layernorm`) and Figure 1's Projection Block.
  - **Minor Figure 1 Drift:** `fig_architecture.pdf` is byte-identical to the original submission (`e95812f9e571...`) and still says `"Mean Pooling over emoji list"` and `"= 0 (zero vector) if no emoji in sentence"` (omitting `"or all extracted emoji are OOV"` and conflicting slightly with codepoint extraction `emoji.EMOJI_DATA`). Symbol names (`h_text`, `v_raw`, `h_emoji`) also differ slightly from Equations (1), (3), (4) (`\mathbf{h}_t`, `\bar{\mathbf{v}}_e`, `\mathbf{h}_e`).
- **ASL + CB (`main.tex` lines 126–132, PDF p. 4):** Properly removes the unsupported *"nearly uniform"* claim from the original submission and reports the independently verified range `0.6383 to 1.2804` (`beta = 0.999`, positive-term only).

### 2.6 Experimental Protocol & Table 2 (`main.tex` lines 145–173, PDF pp. 5–6)
- Statistical description (`10,000` draws, `numpy.random.default_rng(42)`, centered add-one two-sided p-value, 4-test Holm family, frozen validation thresholds) matches `scripts/r3_evaluate.py` exactly.
- **Minor Omissions in Table 2 (`tab:hparams`, PDF p. 6):** Does not record the pinned `uitnlp/visobert` commit SHA (`196a62afad9cbe4f52a54aabad828b13f0eec59a`), slow tokenizer flag (`use_fast=False`), or PyTorch/NumPy/Python runtime versions.

### 2.7 Matched Results — Section 6.1 & Tables 3–5 (`main.tex` lines 174–228, PDF pp. 6–7)
- Every single printed value in Table 3 (`16` ensemble metrics + `4` seed means/SDs), Table 4 (`4` contrasts, `4` CIs, `4` Holm p-values), and Table 5 (`12` per-seed scores) matches `manuscript_metrics.json` at displayed precision (`4`–`5` decimals).
- **Important Reminder:** These tables match the **December 2 handoff**, NOT the currently merged `main` branch (`a56eacb`), which still has stale Nov 30 numbers.

### 2.8 Historical Results — Sections 6.2–6.5 & Tables 6–8 (`main.tex` lines 229–296, PDF pp. 7–9)
- **BLOCKING NUMERICAL / LABELING ERROR IN TABLE 7 (`main.tex` lines 253–272, PDF p. 8, AND `Reviewer3_response.md` Item 6):**
  - Direct verification against `artifacts/historical/auxiliary_single_seed/c4_losses/C4_summary.csv` and recomputation on `artifacts/historical/auxiliary_single_seed/c4_losses/*/test_probs.npy` proves that **Table 7's columns are mislabeled**:
    - Column printed as `MF1-opt` (`0.6305`, `0.6435`, `0.6349`, `0.6295`, `0.6272`, `0.6350`, `0.6369`) is actually **Validation tuned Macro-F1 (`Val MF1`)**!
    - Column printed as `MF1-0.5` (`0.6096`, `0.6168`, `0.6165`, `0.6147`, `0.6131`, `0.6143`, `0.6165`) is actually **Test tuned Macro-F1 (`Test MF1`)**!
    - Independently recomputed actual **Test `MF1@0.5`** values from the archived `test_probs.npy` files are `BCE=0.6084`, `Weighted BCE=0.6151`, `Focal=0.5893`, `LDAM=0.6006`, `DBLoss=0.5784`, and `ZLPR=0.6179` (where `ZLPR`, NOT Weighted BCE, is highest at threshold `0.5`!).
    - Confirming anchor: row `ASL` (`0.6369` / `0.6165`) is byte-identical to `4a_A2_emovis_mean_asl` seed 42's `Val MF1 = 0.636941` and `Test MF1 = 0.616455`.
  - **Impact:** This explains Reviewer 3's Minor Comment #2 (why `0.6435` exceeded every 3-seed test score: it was a **validation** score, not a test score!). Both Table 7's caption/headers in `main.tex`/`EmoViS_Reviewer3_revised.pdf` AND Item 6 in `Reviewer3_response.md` must be corrected before submission!
- **MAJOR METRIC AMBIGUITY IN SECTION 6.4 (`main.tex` line 275, PDF p. 8):**
  - States *"the fused ASL reference obtained 0.6236 tuned Macro-F1... and MulSupCon obtained 0.5708."* Direct evaluation of `artifacts/historical/auxiliary_single_seed/c6a_mulsupcon/MulSupCon__seed42/test_probs.npy` shows `0.570756` (`0.5708`) is **fixed-threshold `0.5`** Macro-F1 (and no `val_probs.npy` exists), not validation-tuned Macro-F1.
- **MODERATE PROVENANCE NOTE IN TABLE 6 (`main.tex` line 240, PDF p. 8):**
  - `A0` seed scores `0.6133 / 0.6231 / 0.6155` trace to stale `multi_seed_results.csv` whose threshold snapshot is unresolved, whereas verified `4a_A0` seed refits yield `0.6134 / 0.6215 / 0.6138`. Note this explicitly or move Table 6 to supplementary material.
- **Section 6.2 Historical C3 paragraph (`main.tex` line 249, PDF p. 7):** Properly prints recalculated C3 metrics (`0.6329`, `0.6309`, `0.6486`, `0.6878`) and discloses unresolved `0.6214` / `0.6550` and 4A-A3 `0.6875` mAP lineage.
- **Table 8 Per-Class Behavior (`main.tex` lines 277–295, PDF p. 9):** Properly caveats that `A0` vs. `C3` spans multiple changes and cannot be attributed to emoji fusion.

### 2.9 Emoji Coverage, Subgroup Analysis & Qualitative Audit — Section 6.6 & Table 9 (`main.tex` lines 297–320, PDF pp. 9–10)
- All coverage numbers (`529/2,067` = `25.59%`, `700/960` = `72.92%`, `536/2,067` = `25.93%`, `1,531` absent) and Table 9 subgroup entries match `p04_verification.json` and our independent mask verification.
- **MAJOR CLARIFICATION NEEDED (`main.tex` line 298):** Writing *"Every label has at least one positive example in each subset"* understates severe class sparsity in the 536-comment emoji subgroup, where `curiosity` and `neutral` have only **8 positives each** (and `confusion=17`, `realization=18`, `admiration=19`, `surprise=19`, `disapproval=20`). State the minimum per-label positive support (`min = 8` in emoji-present; `min = 38` in emoji-absent) so readers understand why 28-class Macro-F1 CIs are wide (`[-0.010, +0.032]`).
- **Dual RNG Transparency (`main.tex` lines 172 vs. 317):** Full-test primary tests use `numpy.random.default_rng(42)` while subgroup tests use `numpy.random.RandomState(42)`. Accurately documented, though worth verifying if Reviewer 1 agrees to keep this distinction explicit.

### 2.10 Discussion, Operational Relevance, Limitations & Conclusion (`main.tex` lines 321–339, PDF pp. 10–11)
- **Section 7.2 Operational Relevance (`line 328`):** Mentions *"on-device or at an edge gateway"* without empirical latency/memory measurements; consider trimming or clearly qualifying as an architectural remark.
- **Section 8 Limitations (`line 333`):** Should also mention that R1's 3 frozen wrapper/logging scripts (`kaggle_runner.py`, `p02_logging.py`, `run_decisive_ablations.py`) were absent from the verification packet (`input_audit.json` line 523) and ensure public repository artifact URLs/hashes match the final reconciled repository state.
- **Anonymity (`lines 26–40`, PDF pp. 1–13):** Compiled `EmoViS_Reviewer3_revised.pdf` cleanly hides author names/emails/student IDs; editable `main.tex` keeps them gated behind `\ifdefined\EmoViSNamedAuthors`. Confirm AMI 2027 stage requirement before final build.

### 2.11 References & Response-Letter Cross-Check (`references.bib`, PDF pp. 11–13, `Reviewer3_response.md`)
- All `18` bibliography entries in `references.bib` render cleanly on PDF pp. 11–13 with no missing keys or `[?]` citations.
- All page and table pointers in `Reviewer3_response.md` match the 13-page compiled PDF, **except** Item 6 repeats the Table 7 `Val MF1` / `Test MF1` column-mislabeling error!

---

## 3. Prioritized Revision Plan (Do Not Apply Until Lead & R1 Finalize)

### Priority 1 — Mandatory Blocking Corrections
1. **Fix Table 7 (`main.tex` lines 253–272) & `Reviewer3_response.md` Item 6:** Relabel columns truthfully to `Val MF1-opt` and `Test MF1-opt` (from `C4_summary.csv`), explain clearly that `0.6435` was the **validation** score while Test `MF1-opt` was `0.6168`, and optionally include recomputed Test `MF1@0.5` (`0.6151` WBCE, `0.6179` ZLPR) or move Table 7 to supplementary material.
2. **Revise Title & Running Head (`main.tex` lines 23–24):** Remove or qualify `"Loss Design"` so the title strictly matches the four-cell scope.

### Priority 2 — Important Scientific & Accuracy Corrections
3. **Clarify `MulSupCon` cutoff (`Section 6.4`, line 275):** Explicitly label `0.5708` as fixed-threshold `0.5` Macro-F1 (`MF1@0.5`).
4. **Report Minimum Subgroup Support (`Section 6.6`, line 298):** Replace *"at least one positive example"* with exact minimums (`min = 8` for `curiosity` and `neutral` in `n = 536`; `min = 38` for `relief` in `n = 1,531`).
5. **Disclose R1 Wrapper Source Limit (`Section 8`, line 333)** and clarify `A0` stale vs. verified seed numbers if Table 6 remains in the main text.
6. **Integrate Reviewer 01 P05 (novelty framing, related work) and P06 decision** once finalized.

### Priority 3 — Optional Polish
7. Add `uitnlp/visobert` commit SHA (`196a62afad9cbe4f52a54aabad828b13f0eec59a`) and `use_fast=False` to Table 2.
8. Update `figures/fig_architecture.pdf` label from `"over emoji list"` to `"over extracted emoji codepoints"` and note `"no emoji or all OOV"` under `v_raw = 0`, aligning symbol names with Eq. (1)–(5).
9. Consider moving historical Tables 6, 7, and 8 to supplementary material (if AMI 2027 permits) to further streamline narrative clarity per Reviewer 3 Weakness #4.
