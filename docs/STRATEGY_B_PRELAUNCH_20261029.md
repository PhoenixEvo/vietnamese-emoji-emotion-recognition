# Strategy B pre-launch status: 2026-10-29

Status: BLOCKED BEFORE TRAINING. This is an incomplete pre-launch report, not an authorization to launch. The owner's required final GO gate remains active. No training, inference, subset scoring, or bootstrap evaluation has been performed. The target is Kaggle T4 x2; the local GPU is excluded.

## Owner-terminal evidence received

The owner supplied successful output from Kaggle API 1.7.4.5. It establishes account visibility of:

| Object | Reference | Evidence scope |
|---|---|---|
| Existing notebook | `nhatphatnguyen/emovis-decisive-ablation-experiments` | Listed; lastRunTime `2026-09-29 16:03:41.333000` as returned, not independently interpreted as session-start evidence |
| Input dataset | `nhatphatnguyen/vigoemotions` | Listed; size 16,251,415 bytes; lastUpdated `2026-09-27 09:08:45.380000` |
| Existing artifact dataset | `nhatphatnguyen/emovis-decisive` | Listed; size 5,864,341,113 bytes; lastUpdated `2026-09-29 08:19:32.660000` |

Dataset names and total sizes do not validate their contents, versions, splits, or hashes. A kernels list does not establish available GPU quota, current active sessions, or T4 x2 availability. AdaFoB resources are outside this campaign and will not be modified.

The agent-side network previously failed to resolve `api.kaggle.com`. Successful CLI access from the owner's terminal does not resolve that agent-side restriction. The collection script below therefore runs in the owner's terminal and saves files in the shared project for subsequent inspection.

## Approved campaign, unchanged

| Configuration | Input | Branch | Loss | CB | Seeds |
|---|---|---|---|---|---|
| B-C0 | Normalized text with emoji descriptions | Off | Training-only weighted BCE | Off | 42, 1, 7 |
| B-C1 | Same text as B-C0 | Fixed Emoji2Vec branch | Same weighted BCE | Off | 42, 1, 7 |
| B-A3 | Same text as B-C0 | Same branch as B-C1 | ASL, exponents positive/negative 0/4, clip 0.05 | Positive-term effective-number weights, beta 0.999, unit mean | 42, 1, 7 |

Exactly nine runs; no additional seeds, factorial cells, losses, representation controls, tuning, or automatic retries. A failed run must be recorded and reported before any retry is considered.

Approved common settings: official 16,531/2,066/2,067 train/validation/test split and existing 28-label order; uitnlp/visobert; masked mean pooling; length 160; global train/evaluation batch 32/64; head dropout 0.2; AdamW, learning rate 5e-5, weight decay 0.01; maximum 12 epochs; one warmup epoch then linear decay; patience 3; gradient clip 1.0; fp32; training-only BCE positive weights (N-n_k)/n_k; checkpoint selection by fixed-0.5 validation Macro-F1; unchanged validation threshold grid and policies; seed probabilities averaged before fitting ensemble thresholds; transformers==4.52.4 throughout.

## Required gates

| Gate | Current finding | Status |
|---|---|---|
| a: Complete package lock | transformers==4.52.4 is an approved target, not an observed campaign installation. Full resolved Kaggle pip freeze, Python, CUDA/driver and image identity remain unknown. Historical notebook packages are insufficient evidence of the future environment. | BLOCKED |
| a: Model/tokenizer revisions | No immutable Hugging Face commit, resolved model/tokenizer file inventory, or weight/tokenizer SHA256s have been established for this campaign. | BLOCKED |
| a: Data identity | Local counts and hashes are recorded below. The Kaggle input bytes and version still need comparison; neither local nor remote filenames establish official-input identity. | PARTIAL |
| a: Hardware/topology | Requested: two T4 GPUs. No campaign hardware has been allocated or observed. Proposed topology is discussed below; it is not yet executable campaign code. | BLOCKED |
| b: Same executed pooling/projection | Existing reusable definitions can be inspected; the approved B-C0/B-C1/B-A3 campaign entry point has not yet been implemented or executed. | BLOCKED |
| c: Quota/session plan | Current available GPU quota, active allocations, per-session wall limit, and two-T4 charging basis are unknown. | BLOCKED |
| d: Final estimate and GO | Only the previous provisional estimate exists. It cannot be promoted to a final estimate before hardware/topology/session confirmation. No GO has been received following a completed report. | BLOCKED |

## Existing code anchors, not an executed-code certification

`scripts/run_decisive_ablations.py`:

- Lines 380-389: shared masked mean pooling computes the masked token sum divided by the non-padding mask sum.
- Lines 404/410 and 432/451: both the text-only and branch definitions use `MaskedMeanPooling`.
- Lines 435-439: branch projection is `Linear -> GELU -> LayerNorm`.
- Lines 442-447: fusion is `Linear -> GELU -> Dropout -> Linear` after concatenation.
- Line 655 selects a single CUDA device; the existing training path does not implement two-GPU execution.
- Line 686 uses weighted BCE for this runner. It does not implement the approved three-configuration campaign.

`src/c3_clean/model.py` contains corresponding mean-pooling and branch definitions. Its old orchestration is not an approved drop-in substitute: `src/c3_clean/losses.py`, `build_loss`, uses unweighted BCE for `A0_controlled_text_BCE`, while the new B-C0/B-C1 require training-frequency positive weights. Existing pipeline files will not be silently changed or launched under their old experiment names.

Proposed campaign topology for review: one process with `torch.nn.DataParallel` across exactly two T4 devices; global training batch 32 split across both GPUs; outputs gathered before calculating the full-batch mean loss. Use the identical topology in all nine runs. This avoids introducing a DistributedSampler that can duplicate rows to pad a distributed epoch. It is a proposal, not a tested implementation or performance claim. All three configurations must share one pooling implementation; B-C1/B-A3 must instantiate the same projection/fusion class and differ only in the approved loss settings. B-C0 has no emoji projection.

The report required before GO must show the final executed entry point, source hashes and actual line anchors; the existing-code list above does not satisfy that gate.

## Session and cost proposal

The previous plan estimated 13.5-18 hours total wall time and 27-36 allocated T4 GPU-hours if both devices are charged throughout. These are provisional planning values derived in the earlier plan, not measurements of a new runner or confirmation of Kaggle's present accounting.

Until the current wall limit is established, do not claim nine runs fit one session. Conditional split proposal: three sequential sessions, one seed per session; each session executes B-C0, B-C1 and B-A3 for that seed in fixed order. The previous range apportions to 4.5-6 hours wall time and 9-12 allocated GPU-hours per three-run session, excluding setup/transfers. This does not guarantee fit. There must be no overlapping campaign sessions or automatic recovery/retraining of failed runs.

Every session must validate the identical resolved package lock, model/tokenizer bytes, source/config/data hashes, GPU type/count and topology before any training. Changed environments must stop the campaign. Per-session identity and environment records must be retained. Paper additions must disclose multi-session execution if used. Current quota may be insufficient for the upper end; do not submit on the assumption that historical quota remains available.

## Local inventory verified without model execution

The collector's successful offline verification recorded 16,531/2,066/2,067 rows and the same unique-ID counts for train/validation/test. This is a file inventory only, not a completed semantic, label-support, or leakage audit.

| Local input | SHA256 |
|---|---|
| data/vigoemotions/train.csv | d8c5302bfbfd42c83fc873aff104918fae62da0bad69768c0b46a23a680a218f |
| data/vigoemotions/val.csv | 7a2da63676e4ba2ca4a8c97d61f5d731181083c236591e74a345f124e6d65ff3 |
| data/vigoemotions/test.csv | fa329b6116514f296e7a19e41fe1c6a4ffc840ca2d67c8e66822ec29fd3c09f8 |
| data/emoji2vec.bin | ca13da2b9a5329ee346d75f49a821e56c990373f637086a7e70cbc96c2fda11c |
| docs/label_dict.json | 5015c6952d46df7fb1fafebedb9313bfff517e777fe3a80f2324a0f4bf0a371e |

Preprocessing-resource and reusable-source hashes are also retained in `local_hashes.json` in the offline evidence directory:

`outputs/strategy_b_prelaunch/20261029T072630599Z_b65a1b9a/`

Offline command actually completed:

```powershell
& .\scripts\collect_strategy_b_prelaunch.ps1 -Offline
```

Observed output: `Status: OFFLINE_ONLY`, `Manuscript unchanged: True`, exit code 0. The first offline test exposed a PowerShell generic-list serialization error; the new script was corrected and the successful verification used `ToArray()`. The incomplete first collection directory is retained and must not be mistaken for a completed report.

A separate Windows PowerShell invocation was refused with `AuthorizationManager check failed`; compatibility in that shell is unverified. The installed bundled PowerShell 7 executable completed the offline check with exit code 0 and retained its separate evidence in `outputs/strategy_b_prelaunch/20261029T072940594Z_27961396/`. Use that tested executable below; no execution-policy setting is changed.

## Owner-terminal collection, no launch

Run from any working directory:

```powershell
$prelaunchShell = 'C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\powershell\pwsh.exe'
& $prelaunchShell -NoProfile -File 'C:\Users\Admin\Documents\FUTURE\NLPR\Project\vietnamese-emoji-emotion-recognition\scripts\collect_strategy_b_prelaunch.ps1'
```

The script uses a fixed read-only CLI allowlist. It reads the old notebook's status, downloads its source/metadata, saves first-page file listings and metadata for the two EmoViS datasets, and downloads the small ViGoEmotions ZIP without extracting or altering it. It does not download the 5.86 GB artifact dataset, push notebooks, enable GPUs, install packages, or access AdaFoB resources. Any CLI failure stops further collection and records its failure. Inspect listing continuation tokens before claiming a complete file inventory.

After it finishes, provide the printed collection folder and status. The files already reside in the shared workspace and do not need to be pasted or uploaded again. Also provide the current GPU quota, active-session state and displayed session limit as text. Do not expose credentials or upload `kaggle.json`.

## Contradictions and manuscript preservation

No new hard within-manuscript contradiction was established during this collection preparation. Earlier artifact concerns are not treated as authority to modify the owner's verified manuscript. The dataset and code identity questions above are pre-launch blockers; they are not silent corrections to historical paper values.

`main.tex` SHA256 before and after offline verification: `3104894a48540b760e0fb1410ef234196ce1cc9db618c8e266bd29ff7593ab27`.

`references.bib` SHA256 before and after: `db9417ff450bf454c01ab8d842968e42ed586b24bf8ac6c34a6b03110bb4a21c`.

No title, claim, caption, table, numerical value, or existing source wording was changed. No minor manuscript edits have been performed.

## Explicit change record

| Location | Before | After |
|---|---|---|
| scripts/collect_strategy_b_prelaunch.ps1, line 1 onward | File absent | New read-only evidence collector with immutable output folders, local hashes, CLI logs, failure status and protected-manuscript hash comparison |
| docs/STRATEGY_B_PRELAUNCH_20261029.md, line 1 onward | File absent | This blocked-status report, approved configuration scope, current evidence and outstanding gates |
| outputs/strategy_b_prelaunch/20261029T072630599Z_b65a1b9a/ | Folder absent | Offline-only verification inventory and checksums; no predictions or model evaluations |

The manuscript, bibliography, old experiments, old pipeline definitions, and historical result folders are unchanged.
