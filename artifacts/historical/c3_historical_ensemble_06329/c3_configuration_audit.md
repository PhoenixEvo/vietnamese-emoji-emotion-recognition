# C3 configuration audit

Canonical paper name: **C3 Ensemble**  
Technical artifact name: `ASL_Emoji_CB_3seed_ensemble`

## Evidence recovered from this repository

- The executed legacy Kaggle notebook displays tuned test Macro-F1 `0.6329413412542984` and fixed-0.5 Macro-F1 rounded to `0.6309`.
- The executed source references three bundles: `ASL_Emoji_CB__seed42`, `ASL_Emoji_CB_ensemble_seed1`, and `ASL_Emoji_CB_ensemble_seed7`.
- The current notebook source defines a simple `EmojiAwareViSoBERT` with masked mean pooling, a 300-to-768 Emoji2Vec projection, concatenation, and a 1536-to-768-to-28 fusion head.
- The current source/output pair has drifted: the source no longer contains the `ASL_Emoji_CB` experiment definition that generated the displayed output.

## Checkpoint verification

No local checkpoint or probability bundle was available, so checkpoint state-dict verification could not be performed.

## Unresolved assumptions

Until the three historical checkpoints are attached, the model class is an evidence-based inference rather than an exactly recovered configuration. The clean rerun uses: ViSoBERT, max length 128, masked mean pooling, raw-text Emoji2Vec mean vectors, the simple dual branch, ASL (4, 0, 0.05), effective-number positive loss weights (beta 0.999), dropout 0.2, AdamW at 2e-5, one warmup epoch, at most 10 epochs, and seeds 42/1/7.

R-Drop, label graphs, cross-attention, gloss embeddings, C4, and extended data are not part of the canonical C3 configuration unless checkpoint metadata later proves otherwise.

## Artifact search inventory

Searched roots: `["/kaggle/input/datasets/nhatphatnguyen/c3-seed1/vietnamese-emoji-emotion-recognition", "/kaggle/input/datasets/nhatphatnguyen/c3-seed1/vietnamese-emoji-emotion-recognition/outputs", "/kaggle/input/vigoemo-artifacts", "/kaggle/input/datasets", "/kaggle/input"]`

Matching paths: `["/kaggle/input/datasets/nhatphatnguyen/vigoemo-artifacts/ASL_Emoji_CB__seed42", "/kaggle/input/datasets/nhatphatnguyen/vigoemo-artifacts/ASL_Emoji_CB_ensemble_seed1", "/kaggle/input/datasets/nhatphatnguyen/vigoemo-artifacts/ASL_Emoji_CB_ensemble_seed7"]`
