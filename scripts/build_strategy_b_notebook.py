"""Build a self-contained owner-run notebook from the frozen local definitions."""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile


REPO = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip() + "\n"}


def code(text):
    source = text.strip() + "\n"
    ast.parse(source)
    return {"cell_type": "code", "metadata": {}, "source": source, "execution_count": None, "outputs": []}


def build():
    files = {
        "strategy_b_campaign.py": (REPO / "scripts/strategy_b_campaign.py").read_bytes(),
        "strategy_b_legacy.py": (REPO / "scripts/run_decisive_ablations.py").read_bytes(),
        "strategy_b_losses.py": (REPO / "src/c3_clean/losses.py").read_bytes(),
        "emoji2vec.bin": (REPO / "data/emoji2vec.bin").read_bytes(),
    }
    for name in ("patterns.json", "teencode4.txt", "emojis.json", "label_dict.json"):
        files[f"docs/{name}"] = (REPO / "docs" / name).read_bytes()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    payload = buffer.getvalue()
    payload_sha = hashlib.sha256(payload).hexdigest()
    encoded = base64.b85encode(payload).decode("ascii")
    chunks = "\n".join(repr(encoded[i:i + 120]) for i in range(0, len(encoded), 120))
    cells = [
        md("""
# EmoViS Strategy B: matched reproduction on Kaggle T4 x2

Exactly B-C0, B-C1, B-A3 at seeds 42, 1, 7. No factorial, extra seed, new representation, tuning, or automatic retry.
The manuscript and its historical numbers remain unchanged. New results require owner review before paper edits.

**Default: preflight only.** Import this notebook into a new **private** Kaggle notebook, attach
`nhatphatnguyen/vigoemotions`, enable Internet, select **GPU T4 x2**, and run all cells with `MODE='preflight'`.
This downloads the model/tokenizer and records the actual environment; it performs no model forward or training.
The code, preprocessing resources and fixed Emoji2Vec artifact are embedded; no repository clone or separate upload is needed.

Review the preflight's `contract.json`, package freeze, input hashes, subset membership, architecture source and your quota.
The official-input identity cannot be established from dataset names alone. If input paths are ambiguous, the notebook stops.
If needed, send the output of `kaggle datasets files nhatphatnguyen/vigoemotions --csv --page-size 100` for path validation.

After review, train only by setting `MODE='train'`, `GO_TOKEN='GO'`, the printed `APPROVED_CONTRACT_SHA256`,
`OWNER_CONFIRMS_OFFICIAL_INPUTS=True`, the current quota/session values, and the no-other-session confirmation.
Rerun from the configuration cell. A new preflight must reproduce the approved digest before the training cell is allowed.
None of the training flags are enabled in the delivered notebook. Do not use Save & Run All as a second training attempt.
"""),
        code("""
# Owner configuration. Review preflight before enabling training.
MODE = "preflight"                    # "preflight", "train", or "analyze"
SESSION_SEEDS = [42]                   # session 1: [42]; session 2: [1]; session 3: [7]
DATA_DIR = None                        # auto-discover a unique train.csv/val.csv/test.csv directory
MODEL_REVISION = None                  # first preflight resolves a SHA; contract pins it thereafter
REFERENCE_CONTRACT_PATH = None         # required for seed 1/7: attached session-1 contract.json
PRIOR_ARTIFACT_ROOTS = []               # attach all earlier campaign outputs; detects attempted seeds
GO_TOKEN = ""                          # enter exactly "GO" only after reviewing the preflight
APPROVED_CONTRACT_SHA256 = ""           # copy the exact printed digest, never an arbitrary value
OWNER_CONFIRMS_OFFICIAL_INPUTS = False  # reviewed official CSVs/IDs/labels/hashes, no row selection
AVAILABLE_GPU_HOURS = None             # verify provider accounting; session estimate assumes both GPUs charged
MAX_SESSION_WALL_HOURS = None           # current displayed limit, allowing setup time above estimated training
NO_OTHER_ACTIVE_GPU_SESSIONS = False
ANALYSIS_ARTIFACT_ROOTS = []            # for CPU finalizer: paths containing all three saved session outputs
assert MODE in {"preflight", "train", "analyze"}
"""),
        md("""
## Install only the required pinned packages

PyTorch/CUDA remain those in the Kaggle GPU image and are recorded, rather than guessed. The complete installed package
inventory is locked by the first contract; subsequent training sessions must match it exactly or stop.
Pinned dependencies below supply the approved Transformers version, its tokenizer runtime, the emoji detector,
the fixed-vector reader, and the SentencePiece tokenizer. No other experimental dependency is introduced.
If an incompatible version was already imported, restart the Python session rather than mixing loaded versions.
"""),
        code("""
import os, sys, subprocess, importlib.metadata
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
PINS = {"transformers": "4.52.4", "tokenizers": "0.21.4", "emoji": "2.15.0",
        "gensim": "4.4.0", "sentencepiece": "0.2.0"}
needed = []
for name, expected in PINS.items():
    try:
        observed = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        observed = None
    if observed != expected:
        if name in sys.modules:
            raise RuntimeError(f"Restart Python before installing {name}=={expected}; a different version is loaded")
        needed.append(f"{name}=={expected}")
if needed:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *needed])
print({name: importlib.metadata.version(name) for name in PINS})
"""),
        md("""
## Materialize the embedded, checksummed source bundle

The old decisive runner is embedded unchanged and imported only for its preprocessing, model, dataset helper,
and threshold definitions. Its old main entry point is never called. The new campaign entry point admits only
the three approved configurations. B-C0 uses the same masked mean pool as B-C1/B-A3; B-C1 and B-A3 use the exact same
`EmojiBranchModel` class: emoji projection `Linear -> GELU -> LayerNorm`, then concatenation and
fusion `Linear -> GELU -> Dropout -> Linear`. Extra branch/head capacity remains part of the B-C1 versus B-C0 comparison.
"""),
        code("""
import base64, hashlib, io, json, zipfile
from pathlib import Path
BUNDLE = Path("/kaggle/working/emovis_strategy_b_bundle_v1")
PAYLOAD_SHA256 = """ + repr(payload_sha) + "\nPAYLOAD_B85 = (\n" + chunks + "\n)\n" + """
payload = base64.b85decode(PAYLOAD_B85)
assert hashlib.sha256(payload).hexdigest() == PAYLOAD_SHA256, "Embedded archive corruption"
BUNDLE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for item in archive.infolist():
        relative = Path(item.filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("Unsafe embedded path")
        target = BUNDLE / relative
        data = archive.read(item)
        if target.exists():
            if target.read_bytes() != data:
                raise RuntimeError(f"Existing bundle differs; no overwrite: {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)
manifest = json.loads((BUNDLE / "payload_manifest.json").read_text())
for relative, expected in manifest.items():
    assert hashlib.sha256((BUNDLE / relative).read_bytes()).hexdigest() == expected, relative
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))
import strategy_b_campaign as campaign
print("Verified source/resource bundle:", BUNDLE)
print("Source and loss files are inspectable as ordinary .py files in the output.")
"""),
        md("""
## Preflight and frozen emoji membership

This checks split row counts (16,531/2,066/2,067), unique/nonempty/disjoint IDs, valid label indices and nonempty raw text,
and records file hashes and target/ID-order hashes. It never drops rows or rewrites a CSV. Repeated label indices, if present,
are reported and retain the original binary multi-hot semantics; review them before approving the contract.

The subgroup detector is frozen on original raw text before any probabilities are loaded: Unicode sequences detected by
`emoji.emoji_list`, package 2.15.0. Text emoticons/aliases are not added to the subgroup definition.
The notebook reports n, percentage and its difference from the historical 26.03%; Table 1 is left unchanged.
This detector is separate from the unchanged decisive runner's codepoint-based Emoji2Vec lookup/OOV mean policy.

Expected hardware is exactly two T4 GPUs, one process with DataParallel, global batches 32/64, fp32, no AMP/TF32.
Preflight records all package versions, driver, CUDA/cuDNN, GPU names, immutable model/tokenizer revision and file SHA256s.
No encoder or decoder forward is executed in this section.
"""),
        code("""
CTX = None
if MODE in {"preflight", "train"}:
    CTX = campaign.preflight(BUNDLE, DATA_DIR, REFERENCE_CONTRACT_PATH, MODEL_REVISION)
else:
    print("CPU analysis mode: GPU/model preflight skipped.")
"""),
        md("""
## Owner-controlled training gate

**Do not run training until you have reviewed the preflight and entered its exact digest plus GO.**
The original estimate was 13.5-18 total wall hours / 27-36 allocated T4 GPU-hours for nine runs; this runner has not
been benchmarked. Per three-run session, the planning range is 4.5-6 wall hours / 9-12 allocated GPU-hours, plus setup.
Verify current quota, session limit and provider charging yourself. The notebook refuses to assume these values.

Use seed 42, then seed 1, then seed 7, each as a separate session with three configurations in fixed order.
For seed 1/7 attach the first session's output and point `REFERENCE_CONTRACT_PATH` to its `contract.json`;
attach all previous campaign outputs in `PRIOR_ARTIFACT_ROOTS`. Identical source/data/model/environment contracts are required.
If a run fails or a contract differs, stop and share the retained logs. No auto-resume, retry or seed swap occurs.
All improving epoch checkpoints have unique filenames; none are deleted or overwritten.

After each session preserve the full output, including checkpoints, before ending it. Use a quick save of the interactive
results where supported; a fresh Save & Run All would execute a new job. Do not submit the training notebook twice.
Automatic duplicate detection cannot see an old session whose outputs you have not attached.
"""),
        code("""
if MODE == "train":
    if not OWNER_CONFIRMS_OFFICIAL_INPUTS:
        raise RuntimeError("Review and confirm the official input bytes/labels in the preflight before training")
    campaign.train_session(CTX, SESSION_SEEDS, GO_TOKEN, APPROVED_CONTRACT_SHA256,
                           AVAILABLE_GPU_HOURS, MAX_SESSION_WALL_HOURS,
                           NO_OTHER_ACTIVE_GPU_SESSIONS, PRIOR_ARTIFACT_ROOTS)
else:
    print("Training skipped. MODE is", repr(MODE), "; no model evaluation was requested.")
"""),
        md("""
## CPU-only finalizer, after all nine runs

In a **CPU** Kaggle session set MODE to `analyze`, attach all three complete outputs and list their parent paths in
`ANALYSIS_ARTIFACT_ROOTS`. This cell never constructs a model or loads a checkpoint. It refuses missing, duplicate,
failed, misaligned, checksum-mismatched or non-matching-contract runs. No historical arrays are substituted.
It needs the same NumPy/SciPy/scikit-learn/pandas/emoji versions as training; copy exact versions from the recorded lock
if the CPU image differs, restart Python if needed, and retain the analysis lock.

Outputs: per-seed and three-seed sample mean/std (ddof=1), probability-ensemble metrics, emoji/nonemoji metrics,
label supports and paired uncertainty. Thresholds are fitted only on full validation; ensemble thresholds are fitted
after averaging validation probabilities, then held fixed for both test subgroups.
Macro-F1 uses all 28 labels, zero for undefined label F1; AP is zero for labels without positives, included in 28-label mAP.
Micro-F1 uses validation-optimized thresholds. Report these policies when presenting subgroup results.

Primary inference: MF1-opt on three-seed probability ensembles. Four predeclared comparisons share one Holm family:
full-test B-C1-C0, full-test B-A3-C0, emoji B-C1-C0, nonemoji B-C1-C0. Each uses 10,000 paired comment bootstrap resamples,
RNG seed 42, marginal 95% percentile CI and a two-sided centered-bootstrap approximate p-value with plus-one correction.
Holm-adjusted p-values control this four-comparison family; the marginal CIs are not simultaneous intervals.
Uncertainty is conditional on the three fitted models; it does not quantify training-seed sampling uncertainty.
Report null/negative results and disclose the actual multi-session execution. No mechanistic attribution is implemented.
"""),
        code("""
ANALYSIS_ROOT = None
if MODE == "analyze":
    if not ANALYSIS_ARTIFACT_ROOTS:
        raise RuntimeError("Attach all nine new matched artifacts and populate ANALYSIS_ARTIFACT_ROOTS")
    ANALYSIS_ROOT = campaign.analyze(ANALYSIS_ARTIFACT_ROOTS)
else:
    print("CPU finalizer skipped; keep GPU time for approved training only.")
"""),
        md("""
## Export audit files and probability arrays

The small ZIP excludes model checkpoints to avoid duplicating several gigabytes on Kaggle disk. The full saved session
output contains all checkpoints and must also be retained. Save/download `contract.json` and the session report/array ZIP
even after a failure. Do not overwrite a previous output dataset. For later sessions use a new private output version/folder.

No paper edit is performed. Share the saved outputs for independent inspection and approval of new numbers before any
manuscript additions. The statistical tests and synthetic verification do not certify GPU performance or runtime cost.
"""),
        code("""
from IPython.display import FileLink, display
if CTX is not None:
    if MODE != "train" or (Path(CTX["root"]) / "results_ledger.jsonl").exists():
        archive = campaign.package_small(CTX["root"])
        display(FileLink(archive))
if ANALYSIS_ROOT is not None:
    archive = campaign.package_small(ANALYSIS_ROOT)
    display(FileLink(archive))
"""),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"isGpuEnabled": True, "isInternetEnabled": True, "accelerator": "gpu"}}, "cells": cells}
    for i, cell in enumerate(cells):
        cell["id"] = f"strategy-b-{i:02d}"
    path = REPO / "notebooks/EmoViS_Strategy_B_T4x2.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
    print(path)
    print("Notebook bytes:", path.stat().st_size)
    print("Embedded archive SHA256:", payload_sha)


if __name__ == "__main__":
    build()
