#!/usr/bin/env python3
"""Unified CLI for EmoViS repository validation, evaluation, ensembling, statistics, and training.

Designed to execute CPU-only validation, metric reproduction, ensemble construction,
checkpoint header inspection, and statistical testing cleanly without top-level heavy imports
(torch/transformers are lazily imported only when live GPU/CPU inference or training runs).
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import importlib.metadata
import io
import json
import logging
import math
import pickle
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

EMOTION_LABELS: tuple[str, ...] = (
    "amusement", "excitement", "joy", "love", "desire", "optimism", "caring",
    "pride", "admiration", "gratitude", "relief", "approval", "realization",
    "surprise", "curiosity", "confusion", "fear", "nervousness", "remorse",
    "embarrassment", "disappointment", "sadness", "grief", "disgust", "anger",
    "annoyance", "disapproval", "neutral",
)
NUM_LABELS = len(EMOTION_LABELS)

EXPECTED_SPLITS = {
    "train": {"filename": "train.csv", "rows": 16531, "positives": 31545},
    "validation": {"filename": "val.csv", "rows": 2066, "positives": 3958},
    "test": {"filename": "test.csv", "rows": 2067, "positives": 3942},
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def setup_run_logger(output_dir: Path, overwrite: bool, protected_files: Sequence[str]) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [name for name in protected_files if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing artifacts in {output_dir}: {existing}. "
                "Pass --overwrite or choose a new --output-dir."
            )
    logger = logging.getLogger(f"emovis_cli.{output_dir.as_posix()}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(output_dir / "cli_execution.log", mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def record_cli_run(
    output_dir: Path,
    command: str,
    args_dict: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    status: str = "completed",
) -> None:
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = None
    versions = {}
    for pkg in ("numpy", "pandas", "emoji", "pyyaml", "torch", "transformers", "scikit-learn", "gensim"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    record = {
        "command": command,
        "status": status,
        "timestamp_utc": utc_now(),
        "git_commit": git_sha,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "arguments": {
            k: (
                [str(x) if isinstance(x, Path) else x for x in v]
                if isinstance(v, list)
                else (str(v) if isinstance(v, Path) else v)
            )
            for k, v in args_dict.items()
            if k != "func" and not callable(v)
        },
        "input_sha256": dict(input_hashes),
    }
    write_json(output_dir / "cli_run_record.json", record)


# ---------------------------------------------------------------------------
# Pure-Python / NumPy data & checkpoint inspection primitives
# ---------------------------------------------------------------------------

def load_raw_split(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, list[list[int]]]:
    df = pd.read_csv(csv_path, dtype={"id": str, "text": str, "labels": str}, keep_default_na=False)
    if df.columns.tolist() != ["id", "text", "labels"]:
        raise ValueError(f"{csv_path}: expected ['id', 'text', 'labels'], got {df.columns.tolist()}")
    label_lists: list[list[int]] = []
    targets = np.zeros((len(df), NUM_LABELS), dtype=np.int8)
    for row_idx, cell in enumerate(df["labels"].tolist()):
        parsed = ast.literal_eval(cell)
        if not isinstance(parsed, (list, tuple)) or not parsed:
            raise ValueError(f"{csv_path} row {row_idx}: invalid labels {cell!r}")
        row_vals = [int(x) for x in parsed]
        label_lists.append(row_vals)
        for lbl_id in row_vals:
            if not 0 <= lbl_id < NUM_LABELS:
                raise ValueError(f"{csv_path} row {row_idx}: label {lbl_id} out of [0, 27]")
            targets[row_idx, lbl_id] = 1
    return df, targets, label_lists


def load_emoji2vec_vocab(bin_path: Path) -> tuple[set[str], int, int]:
    vocab: set[str] = set()
    with bin_path.open("rb") as handle:
        header = handle.readline().decode("utf-8").strip().split()
        n_words, dim = int(header[0]), int(header[1])
        for _ in range(n_words):
            word_bytes = bytearray()
            while True:
                ch = handle.read(1)
                if ch == b" " or ch == b"":
                    break
                word_bytes.extend(ch)
            vocab.add(word_bytes.decode("utf-8", errors="replace"))
            handle.read(4 * dim)
            nxt = handle.read(1)
            if nxt not in (b"\n", b"\r", b""):
                handle.seek(-1, 1)
    return vocab, n_words, dim


class _DummyTensor:
    def __init__(self, *args: Any) -> None:
        self.args = args


def _rebuild_tensor_v2(
    storage: Any, storage_offset: Any, size: Sequence[int], stride: Any, requires_grad: Any, backward_hooks: Any, metadata: Any = None
):
    return ("Tensor", tuple(size), storage)


class _CkptUnpickler(pickle.Unpickler):
    def persistent_load(self, pid: Sequence[Any]):
        return ("Storage", pid[1], pid[2], pid[4])

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module.startswith("torch"):
            return _DummyTensor
        return super().find_class(module, name)


def inspect_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(ckpt_path, "r") as archive:
        pkl_members = [name for name in archive.namelist() if name.endswith("data.pkl")]
        if not pkl_members:
            raise ValueError(f"No data.pkl inside checkpoint archive {ckpt_path}")
        payload = _CkptUnpickler(io.BytesIO(archive.read(pkl_members[0]))).load()

    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")
    sd_key = next((k for k in ("model_state_dict", "state_dict", "model") if k in payload and isinstance(payload[k], Mapping)), None)
    state_dict = payload[sd_key] if sd_key is not None else payload
    cleaned = {str(k).removeprefix("module.").removeprefix("model."): v for k, v in state_dict.items()}
    head_shapes = {
        k: list(v[1])
        for k, v in cleaned.items()
        if isinstance(v, tuple) and len(v) >= 2 and not k.startswith(("bert.", "backbone.", "text_encoder."))
    }
    encoder_prefixes = sorted({k.split(".", 1)[0] for k in cleaned if k.endswith("embeddings.word_embeddings.weight")})

    if "emoji_projection.1.weight" in head_shapes and len(head_shapes["emoji_projection.1.weight"]) == 1:
        proj_order = "linear_layernorm_gelu"
        detected_arch = "CleanEmojiViSoBERT (4A)"
    elif "emoji_projection.2.weight" in head_shapes and len(head_shapes["emoji_projection.2.weight"]) == 1:
        proj_order = "linear_gelu_layernorm"
        detected_arch = "EmojiAwareViSoBERT / EmojiBranchModel"
    elif "classifier.weight" in head_shapes or "classifier.1.weight" in head_shapes:
        proj_order = "none"
        detected_arch = "TextViSoBERT (Baseline / MeanPooledText)"
    else:
        proj_order = "unknown"
        detected_arch = "unknown"

    val_mf1 = payload.get("val_macro_f1", payload.get("best_validation_macro_f1", payload.get("val_MF1_0.5")))
    return {
        "path": ckpt_path.as_posix(),
        "sha256": sha256_file(ckpt_path),
        "size_bytes": ckpt_path.stat().st_size,
        "top_keys": list(payload.keys()),
        "state_dict_key": sd_key,
        "state_dict_key_count": len(cleaned),
        "encoder_prefixes": encoder_prefixes,
        "detected_architecture": detected_arch,
        "projection_layer_order": proj_order,
        "head_keys_and_shapes": head_shapes,
        "epoch": payload.get("epoch", payload.get("best_epoch")),
        "val_macro_f1": float(val_mf1) if val_mf1 is not None else None,
        "embedded_config": payload.get("config"),
    }


# ---------------------------------------------------------------------------
# Exact metric, threshold, and statistical computations (pure NumPy + math)
# ---------------------------------------------------------------------------

def validate_prob_target_arrays(probs: np.ndarray, targets: np.ndarray, expected_rows: int | None = None) -> None:
    if probs.ndim != 2 or probs.shape[1] != NUM_LABELS:
        raise ValueError(f"Expected probs shape (N, {NUM_LABELS}), got {probs.shape}")
    if targets.shape != probs.shape:
        raise ValueError(f"Targets shape {targets.shape} != probs shape {probs.shape}")
    if expected_rows is not None and probs.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {probs.shape[0]}")
    if not np.isfinite(probs).all() or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("Probabilities contain NaN/inf or values outside [0, 1]")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("Targets contain values outside {0, 1}")


def fit_per_class_thresholds_val_only(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    *,
    source_split: str,
    min_positives: int = 10,
) -> np.ndarray:
    if source_split != "validation":
        raise ValueError(f"Thresholds may only be fit on 'validation', got {source_split!r}")
    validate_prob_target_arrays(val_probs, val_targets)
    grid = np.arange(0.05, 0.95, 0.01)
    thresholds = np.full(NUM_LABELS, 0.5, dtype=np.float64)
    for c in range(NUM_LABELS):
        yc = val_targets[:, c]
        if int(yc.sum()) < min_positives:
            continue
        pc = val_probs[:, c]
        preds = pc[:, None] >= grid[None, :]
        tp = np.logical_and(yc[:, None] == 1, preds).sum(axis=0)
        fp = np.logical_and(yc[:, None] == 0, preds).sum(axis=0)
        fn = np.logical_and(yc[:, None] == 1, ~preds).sum(axis=0)
        den = 2 * tp + fp + fn
        f1s = np.divide(2 * tp, den, out=np.zeros_like(grid, dtype=np.float64), where=den != 0)
        best_t = float(grid[int(np.argmax(f1s))])
        thresholds[c] = float(np.clip(best_t, 0.15, 0.85))
    return thresholds


def average_precision_1d(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = int(y_true.sum())
    if pos == 0:
        return 0.0
    order = np.argsort(y_score, kind="mergesort")[::-1]
    ys = y_score[order]
    yt = y_true[order]
    distinct = np.where(np.diff(ys))[0]
    idxs = np.r_[distinct, yt.size - 1]
    tps = np.cumsum(yt)[idxs]
    fps = 1 + idxs - tps
    prec = tps / (tps + fps)
    rec = tps / pos
    prec = np.r_[prec[::-1], 1.0]
    rec = np.r_[rec[::-1], 0.0]
    return float(-np.sum(np.diff(rec) * prec[:-1]))


def compute_exact_metrics(targets: np.ndarray, probs: np.ndarray, thresholds: float | np.ndarray) -> tuple[dict[str, Any], pd.DataFrame]:
    validate_prob_target_arrays(probs, targets)
    th_arr = np.full(NUM_LABELS, float(thresholds)) if np.isscalar(thresholds) else np.asarray(thresholds, dtype=np.float64)
    if th_arr.shape != (NUM_LABELS,):
        raise ValueError(f"Threshold shape {th_arr.shape} != ({NUM_LABELS},)")
    preds = (probs >= th_arr.reshape(1, -1)).astype(np.int8)
    tp = np.logical_and(targets == 1, preds == 1).sum(axis=0).astype(np.float64)
    fp = np.logical_and(targets == 0, preds == 1).sum(axis=0).astype(np.float64)
    fn = np.logical_and(targets == 1, preds == 0).sum(axis=0).astype(np.float64)
    sup = targets.sum(axis=0).astype(int)
    prec = np.divide(tp, tp + fp, out=np.zeros(NUM_LABELS, dtype=np.float64), where=(tp + fp) != 0)
    rec = np.divide(tp, tp + fn, out=np.zeros(NUM_LABELS, dtype=np.float64), where=(tp + fn) != 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(NUM_LABELS, dtype=np.float64), where=(2 * tp + fp + fn) != 0)

    tp_tot, fp_tot, fn_tot = float(tp.sum()), float(fp.sum()), float(fn.sum())
    micro_den = 2.0 * tp_tot + fp_tot + fn_tot
    sup_sum = int(sup.sum())
    aps = [average_precision_1d(targets[:, c], probs[:, c]) for c in range(NUM_LABELS)]

    metrics = {
        "comments": int(targets.shape[0]),
        "positive_label_support": sup_sum,
        "macro_f1": float(f1.mean()),
        "micro_f1": float(2.0 * tp_tot / micro_den) if micro_den > 0 else 0.0,
        "weighted_f1": float(np.sum(f1 * sup) / sup_sum) if sup_sum > 0 else 0.0,
        "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()),
        "macro_average_precision": float(np.mean(aps)),
        "hamming_loss": float(np.mean(targets != preds)),
        "subset_accuracy_exact_match": float(np.mean(np.all(targets == preds, axis=1))),
    }
    per_class = pd.DataFrame(
        {
            "label_id": np.arange(NUM_LABELS),
            "label": list(EMOTION_LABELS),
            "threshold": th_arr,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "ap": aps,
            "support": sup,
        }
    )
    return metrics, per_class


def load_thresholds_any(bundle_dir: Path) -> tuple[np.ndarray, str]:
    json_path = bundle_dir / "thresholds.json"
    npy_path = bundle_dir / "thresholds.npy"
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return np.asarray(payload, dtype=np.float64), json_path.as_posix()
        return np.asarray([payload[lbl] for lbl in EMOTION_LABELS], dtype=np.float64), json_path.as_posix()
    if npy_path.is_file():
        return np.load(npy_path, allow_pickle=False).astype(np.float64), npy_path.as_posix()
    raise FileNotFoundError(f"Neither thresholds.json nor thresholds.npy found in {bundle_dir}")


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    raw = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(raw, kind="stable")
    adjusted = np.empty_like(raw)
    running_max = 0.0
    m = len(raw)
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * float(raw[idx])))
        adjusted[idx] = running_max
    return adjusted.tolist()


def exact_binom_two_sided_half(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    k_min = min(k, n - k)
    log_half_n = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k_min + 1):
        tail += math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_fast(
    targets: np.ndarray,
    base_preds: np.ndarray,
    trt_preds: np.ndarray,
    *,
    iterations: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    if not (targets.shape == base_preds.shape == trt_preds.shape):
        raise ValueError("Target and prediction shapes must match")
    yb = targets == 1
    bp = base_preds.astype(bool)
    tp_m = trt_preds.astype(bool)

    b_tp = (yb & bp).astype(np.float64)
    b_fp = ((~yb) & bp).astype(np.float64)
    b_fn = (yb & (~bp)).astype(np.float64)
    t_tp = (yb & tp_m).astype(np.float64)
    t_fp = ((~yb) & tp_m).astype(np.float64)
    t_fn = (yb & (~tp_m)).astype(np.float64)

    def _mf1(a_tp: np.ndarray, a_fp: np.ndarray, a_fn: np.ndarray) -> float:
        den = 2.0 * a_tp + a_fp + a_fn
        return float(np.divide(2.0 * a_tp, den, out=np.zeros(NUM_LABELS, dtype=np.float64), where=den != 0).mean())

    base_mf1 = _mf1(b_tp.sum(0), b_fp.sum(0), b_fn.sum(0))
    trt_mf1 = _mf1(t_tp.sum(0), t_fp.sum(0), t_fn.sum(0))
    delta_obs = trt_mf1 - base_mf1

    rng = np.random.default_rng(seed)
    n = len(targets)
    weights = np.empty((iterations, n), dtype=np.float64)
    for i in range(iterations):
        weights[i] = np.bincount(rng.integers(0, n, size=n), minlength=n)

    b_den = 2.0 * (weights @ b_tp) + (weights @ b_fp) + (weights @ b_fn)
    t_den = 2.0 * (weights @ t_tp) + (weights @ t_fp) + (weights @ t_fn)
    b_scores = np.divide(2.0 * (weights @ b_tp), b_den, out=np.zeros_like(b_den), where=b_den != 0).mean(axis=1)
    t_scores = np.divide(2.0 * (weights @ t_tp), t_den, out=np.zeros_like(t_den), where=t_den != 0).mean(axis=1)
    draws = t_scores - b_scores

    p_centered = float((1 + np.count_nonzero(np.abs(draws - delta_obs) >= abs(delta_obs))) / (iterations + 1))
    p_le = float((1 + np.count_nonzero(draws <= 0.0)) / (iterations + 1))
    p_ge = float((1 + np.count_nonzero(draws >= 0.0)) / (iterations + 1))
    p_tail_two = min(1.0, 2.0 * min(p_le, p_ge))
    p_one = float(np.mean(draws <= 0.0))
    return {
        "n_comments": int(n),
        "baseline_macro_f1": base_mf1,
        "treatment_macro_f1": trt_mf1,
        "delta": delta_obs,
        "ci_95_low": float(np.percentile(draws, 2.5)),
        "ci_95_high": float(np.percentile(draws, 97.5)),
        "p_two_sided_centered": p_centered,
        "p_two_sided_tail": p_tail_two,
        "p_one_sided_le_zero": p_one,
        "iterations": int(iterations),
        "seed": int(seed),
    }


def _emoji_masks(test_texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    import emoji

    mask_list = np.asarray([bool(emoji.emoji_list(t)) for t in test_texts], dtype=bool)
    mask_char = np.asarray([any(ch in emoji.EMOJI_DATA for ch in str(t)) for t in test_texts], dtype=bool)
    return mask_list, mask_char


def _write_metrics_bundle(
    output_dir: Path,
    *,
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    test_probs: np.ndarray,
    test_targets: np.ndarray,
    test_texts: Sequence[str] | None,
) -> dict[str, Any]:
    thresholds = fit_per_class_thresholds_val_only(val_probs, val_targets, source_split="validation")
    fixed_metrics, fixed_pc = compute_exact_metrics(test_targets, test_probs, 0.5)
    tuned_metrics, tuned_pc = compute_exact_metrics(test_targets, test_probs, thresholds)
    val_fixed, _ = compute_exact_metrics(val_targets, val_probs, 0.5)
    val_tuned, _ = compute_exact_metrics(val_targets, val_probs, thresholds)

    payload = {
        "threshold_source": "validation_only",
        "thresholds": thresholds.tolist(),
        "validation_fixed_threshold_0_5": val_fixed,
        "validation_tuned_metrics": val_tuned,
        "fixed_threshold_0_5": fixed_metrics,
        "validation_tuned_per_class_thresholds": tuned_metrics,
        "test_fixed_threshold_0_5": fixed_metrics,
        "test_validation_tuned_per_class_thresholds": tuned_metrics,
    }
    write_json(output_dir / "metrics_exact.json", payload)
    write_json(output_dir / "thresholds.json", {EMOTION_LABELS[i]: float(thresholds[i]) for i in range(NUM_LABELS)})

    merged_pc = fixed_pc[["label_id", "label", "precision", "recall", "f1", "ap", "support"]].rename(
        columns={"precision": "fixed_precision", "recall": "fixed_recall", "f1": "fixed_f1"}
    ).merge(
        tuned_pc[["label_id", "threshold", "precision", "recall", "f1"]].rename(
            columns={"precision": "tuned_precision", "recall": "tuned_recall", "f1": "tuned_f1"}
        ),
        on="label_id",
        validate="one_to_one",
    )
    merged_pc.to_csv(output_dir / "per_class_metrics.csv", index=False)

    if test_texts is not None and len(test_texts) == len(test_targets):
        mask_list, mask_char = _emoji_masks(test_texts)
        sub_rows = []
        for detector_name, mask in (("emoji_list", mask_list), ("char_emoji_data", mask_char)):
            for subset_name, m_arr in (("emoji_present", mask), ("emoji_absent", ~mask)):
                for mode_name, th_val in (("fixed_0.5", 0.5), ("validation_tuned", thresholds)):
                    met, _ = compute_exact_metrics(test_targets[m_arr], test_probs[m_arr], th_val)
                    sub_rows.append({"detector": detector_name, "subset": subset_name, "threshold_mode": mode_name, **met})
        pd.DataFrame(sub_rows).to_csv(output_dir / "subgroup_metrics.csv", index=False)

    return payload


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_validate_data(args: argparse.Namespace) -> int:
    import emoji

    out_dir = Path(args.output_dir)
    logger = setup_run_logger(out_dir, args.overwrite, ["data_validation_report.json", "emoji_coverage_comparison.csv"])
    data_dir = Path(args.data_dir)
    docs_dir = Path(args.docs_dir)
    e2v_path = Path(args.emoji2vec_path)

    input_hashes: dict[str, str] = {}
    splits_summary: dict[str, Any] = {}
    frames: dict[str, pd.DataFrame] = {}

    for split_name, spec in EXPECTED_SPLITS.items():
        path = data_dir / spec["filename"]
        raw = path.read_bytes()
        lf_bytes = raw.replace(b"\r\n", b"\n")
        input_hashes[path.as_posix()] = sha256_bytes(raw)
        df, targets, label_lists = load_raw_split(path)
        dup_rows = [
            {"row": i, "id": df["id"].iloc[i], "labels": vals}
            for i, vals in enumerate(label_lists)
            if len(vals) != len(set(vals))
        ]
        if len(df) != spec["rows"]:
            raise AssertionError(f"{split_name}: expected {spec['rows']} rows, got {len(df)}")
        if df["id"].nunique() != len(df) or (df["id"] == "").any() or (df["text"] == "").any():
            raise AssertionError(f"{split_name}: duplicate/empty IDs or empty text")
        if dup_rows:
            raise AssertionError(f"{split_name}: duplicate label IDs found in {len(dup_rows)} row(s): {dup_rows[:3]}")
        if int(targets.sum()) != spec["positives"]:
            raise AssertionError(f"{split_name}: expected {spec['positives']} positives, got {int(targets.sum())}")
        frames[split_name] = df
        splits_summary[split_name] = {
            "path": path.as_posix(),
            "rows": len(df),
            "unique_ids": int(df["id"].nunique()),
            "raw_label_entries": sum(len(x) for x in label_lists),
            "multi_hot_positives": int(targets.sum()),
            "duplicate_label_rows": len(dup_rows),
            "raw_sha256": sha256_bytes(raw),
            "lf_normalized_sha256": sha256_bytes(lf_bytes),
            "ordered_ids_sha256": sha256_bytes("\n".join(df["id"].tolist()).encode("utf-8")),
            "label_supports": targets.sum(axis=0).astype(int).tolist(),
        }

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = set(frames[left]["id"]) & set(frames[right]["id"])
        if overlap:
            raise AssertionError(f"ID overlap between {left} and {right}: {len(overlap)}")

    label_dict_path = docs_dir / "label_dict.json"
    label_dict = json.loads(label_dict_path.read_text(encoding="utf-8"))
    expected_map = {str(i): lbl for i, lbl in enumerate(EMOTION_LABELS)}
    if label_dict != expected_map:
        raise AssertionError("docs/label_dict.json does not match canonical 28-label ordering")
    input_hashes[label_dict_path.as_posix()] = sha256_file(label_dict_path)

    cov_rows = []
    if e2v_path.is_file():
        input_hashes[e2v_path.as_posix()] = sha256_file(e2v_path)
        e2v_vocab, n_words, dim = load_emoji2vec_vocab(e2v_path)
        for split_name, df in frames.items():
            texts = df["text"].tolist()
            for policy in ("emoji_list_strip_vs", "emoji_list_exact", "char_emoji_data"):
                comments_with, occ, cov = 0, 0, 0
                for text in texts:
                    if policy == "char_emoji_data":
                        seq = [ch for ch in text if ch in emoji.EMOJI_DATA]
                    else:
                        seq = [item["emoji"] for item in emoji.emoji_list(text)]
                    if seq:
                        comments_with += 1
                    occ += len(seq)
                    for tok in seq:
                        if tok in e2v_vocab or (
                            policy == "emoji_list_strip_vs"
                            and tok.replace("\ufe0f", "").replace("\ufe0e", "") in e2v_vocab
                        ):
                            cov += 1
                cov_rows.append(
                    {
                        "split": split_name,
                        "policy": policy,
                        "emoji_version": emoji.__version__,
                        "comments": len(texts),
                        "comments_with_emoji": comments_with,
                        "emoji_comment_pct": round(100.0 * comments_with / len(texts), 4),
                        "occurrences": occ,
                        "covered_occurrences": cov,
                        "occurrence_coverage_pct": round(100.0 * cov / occ, 4) if occ else 0.0,
                        "emoji2vec_vocab_size": n_words,
                        "emoji2vec_dim": dim,
                    }
                )
        pd.DataFrame(cov_rows).to_csv(out_dir / "emoji_coverage_comparison.csv", index=False)

    write_json(
        out_dir / "data_validation_report.json",
        {"status": "passed", "splits": splits_summary, "cross_split_overlap": 0, "emoji_coverage": cov_rows},
    )
    record_cli_run(out_dir, "validate-data", vars(args), input_hashes, status="passed")
    logger.info("Data validation PASSED for %s", data_dir)
    return 0


def cmd_validate_artifacts(args: argparse.Namespace) -> int:
    bundle_dir = Path(args.bundle_dir)
    out_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    logger = setup_run_logger(out_dir, args.overwrite, ["artifact_validation_report.json"])

    val_df, val_ref_y, _ = load_raw_split(data_dir / "val.csv")
    test_df, test_ref_y, _ = load_raw_split(data_dir / "test.csv")
    val_ref_ids = val_df["id"].tolist()
    test_ref_ids = test_df["id"].tolist()

    input_hashes: dict[str, str] = {}
    arrays: dict[str, Any] = {}
    for name in ("val_probs", "val_targets", "test_probs", "test_targets"):
        p = bundle_dir / f"{name}.npy"
        if not p.is_file():
            raise FileNotFoundError(f"Missing required array {p}")
        input_hashes[p.as_posix()] = sha256_file(p)
        arrays[name] = np.load(p, allow_pickle=False)

    validate_prob_target_arrays(arrays["val_probs"], arrays["val_targets"], expected_rows=2066)
    validate_prob_target_arrays(arrays["test_probs"], arrays["test_targets"], expected_rows=2067)
    val_target_match = bool(np.array_equal(arrays["val_targets"], val_ref_y))
    test_target_match = bool(np.array_equal(arrays["test_targets"], test_ref_y))
    if not val_target_match or not test_target_match:
        raise AssertionError(f"Target alignment failure in {bundle_dir}: val={val_target_match}, test={test_target_match}")

    id_status: dict[str, Any] = {}
    for split_name, ref_ids in (("val", val_ref_ids), ("test", test_ref_ids)):
        jp = bundle_dir / f"{split_name}_ids.json"
        np_p = bundle_dir / f"{split_name}_ids.npy"
        if jp.is_file():
            ids = list(map(str, json.loads(jp.read_text(encoding="utf-8"))))
            id_status[split_name] = {"present": True, "format": "json", "matches_canonical": ids == ref_ids}
            if ids != ref_ids:
                raise AssertionError(f"{jp} ID ordering mismatches canonical {split_name}.csv")
        elif np_p.is_file():
            ids = list(map(str, np.load(np_p, allow_pickle=False).tolist()))
            id_status[split_name] = {"present": True, "format": "npy", "matches_canonical": ids == ref_ids}
            if ids != ref_ids:
                raise AssertionError(f"{np_p} ID ordering mismatches canonical {split_name}.csv")
        else:
            id_status[split_name] = {"present": False, "matches_canonical": None}

    thresholds, th_source = load_thresholds_any(bundle_dir)
    input_hashes[th_source] = sha256_file(Path(th_source))
    recomputed_th = fit_per_class_thresholds_val_only(arrays["val_probs"], arrays["val_targets"], source_split="validation")
    th_max_diff = float(np.max(np.abs(thresholds - recomputed_th)))

    ckpt_info = None
    for candidate in [bundle_dir / "best_checkpoint.pt", *sorted(bundle_dir.glob("*.pt"))]:
        if candidate.is_file():
            ckpt_info = inspect_checkpoint(candidate)
            input_hashes[candidate.as_posix()] = ckpt_info["sha256"]
            break

    report = {
        "status": "passed",
        "bundle_dir": bundle_dir.as_posix(),
        "val_target_match": val_target_match,
        "test_target_match": test_target_match,
        "id_status": id_status,
        "thresholds_source": th_source,
        "thresholds_max_abs_diff_from_val_recompute": th_max_diff,
        "checkpoint": ckpt_info,
    }
    write_json(out_dir / "artifact_validation_report.json", report)
    record_cli_run(out_dir, "validate-artifacts", vars(args), input_hashes, status="passed")
    logger.info("Artifact validation PASSED for %s (th_diff=%.2e)", bundle_dir, th_max_diff)
    return 0


def cmd_compute_metrics(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    logger = setup_run_logger(out_dir, args.overwrite, ["metrics_exact.json", "thresholds.json", "per_class_metrics.csv"])

    vp_path, vy_path = Path(args.val_probs), Path(args.val_targets)
    tp_path, ty_path = Path(args.test_probs), Path(args.test_targets)
    val_probs = np.load(vp_path, allow_pickle=False)
    val_targets = np.load(vy_path, allow_pickle=False)
    test_probs = np.load(tp_path, allow_pickle=False)
    test_targets = np.load(ty_path, allow_pickle=False)

    test_texts = None
    data_dir = Path(args.data_dir)
    if (data_dir / "test.csv").is_file():
        test_df, test_ref_y, _ = load_raw_split(data_dir / "test.csv")
        if not np.array_equal(test_targets, test_ref_y):
            raise AssertionError("Provided test_targets do not match canonical test.csv")
        test_texts = test_df["text"].tolist()

    payload = _write_metrics_bundle(
        out_dir,
        val_probs=val_probs,
        val_targets=val_targets,
        test_probs=test_probs,
        test_targets=test_targets,
        test_texts=test_texts,
    )
    input_hashes = {p.as_posix(): sha256_file(p) for p in (vp_path, vy_path, tp_path, ty_path)}
    record_cli_run(out_dir, "compute-metrics", vars(args), input_hashes, status="completed")
    logger.info(
        "Computed metrics: test MF1-opt=%.6f | MF1-0.5=%.6f | mAP=%.6f",
        payload["test_validation_tuned_per_class_thresholds"]["macro_f1"],
        payload["test_fixed_threshold_0_5"]["macro_f1"],
        payload["test_validation_tuned_per_class_thresholds"]["macro_average_precision"],
    )
    return 0


def cmd_build_ensemble(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    logger = setup_run_logger(
        out_dir,
        args.overwrite,
        ["metrics_exact.json", "thresholds.json", "val_probs.npy", "test_probs.npy", "ensemble_manifest.json"],
    )
    seed_dirs = [Path(d) for d in args.seed_dirs]
    if len(seed_dirs) < 2:
        raise ValueError("Provide at least 2 seed directories for --seed-dirs")

    data_dir = Path(args.data_dir)
    val_df, val_ref_y, _ = load_raw_split(data_dir / "val.csv")
    test_df, test_ref_y, _ = load_raw_split(data_dir / "test.csv")
    val_ids = val_df["id"].tolist()
    test_ids = test_df["id"].tolist()
    test_texts = test_df["text"].tolist()

    input_hashes: dict[str, str] = {}
    val_probs_list, test_probs_list = [], []
    ckpt_signatures = []
    seed_records = []

    for sd in seed_dirs:
        vp = np.load(sd / "val_probs.npy", allow_pickle=False)
        vy = np.load(sd / "val_targets.npy", allow_pickle=False)
        tp = np.load(sd / "test_probs.npy", allow_pickle=False)
        ty = np.load(sd / "test_targets.npy", allow_pickle=False)
        validate_prob_target_arrays(vp, vy, expected_rows=2066)
        validate_prob_target_arrays(tp, ty, expected_rows=2067)
        if not np.array_equal(vy, val_ref_y) or not np.array_equal(ty, test_ref_y):
            raise AssertionError(f"Seed directory {sd} targets do not match canonical CSVs")
        for split_name, expected_ids in (("val", val_ids), ("test", test_ids)):
            jp = sd / f"{split_name}_ids.json"
            if jp.is_file() and list(map(str, json.loads(jp.read_text(encoding="utf-8")))) != expected_ids:
                raise AssertionError(f"Seed directory {sd} {split_name}_ids.json mismatches canonical order")
        for arr_name in ("val_probs.npy", "val_targets.npy", "test_probs.npy", "test_targets.npy"):
            input_hashes[(sd / arr_name).as_posix()] = sha256_file(sd / arr_name)

        ckpt_meta = None
        for cand in [sd / "best_checkpoint.pt", *sorted(sd.glob("*.pt"))]:
            if cand.is_file():
                ckpt_meta = inspect_checkpoint(cand)
                ckpt_signatures.append((ckpt_meta["detected_architecture"], ckpt_meta["projection_layer_order"], ckpt_meta["state_dict_key_count"]))
                break
        val_probs_list.append(vp.astype(np.float64))
        test_probs_list.append(tp.astype(np.float64))
        seed_records.append({"seed_dir": sd.as_posix(), "checkpoint": ckpt_meta})

    if len(set(ckpt_signatures)) > 1:
        raise AssertionError(f"Incompatible checkpoint architectures in ensemble: {ckpt_signatures}")

    ens_val = np.mean(val_probs_list, axis=0).astype(np.float32)
    ens_test = np.mean(test_probs_list, axis=0).astype(np.float32)
    np.save(out_dir / "val_probs.npy", ens_val, allow_pickle=False)
    np.save(out_dir / "val_targets.npy", val_ref_y, allow_pickle=False)
    np.save(out_dir / "test_probs.npy", ens_test, allow_pickle=False)
    np.save(out_dir / "test_targets.npy", test_ref_y, allow_pickle=False)
    write_json(out_dir / "val_ids.json", val_ids)
    write_json(out_dir / "test_ids.json", test_ids)

    payload = _write_metrics_bundle(
        out_dir,
        val_probs=ens_val,
        val_targets=val_ref_y,
        test_probs=ens_test,
        test_targets=test_ref_y,
        test_texts=test_texts,
    )
    write_json(
        out_dir / "ensemble_manifest.json",
        {
            "created_utc": utc_now(),
            "seed_dirs": [sd.as_posix() for sd in seed_dirs],
            "seed_count": len(seed_dirs),
            "checkpoint_compatibility_signatures": ckpt_signatures,
            "seeds": seed_records,
            "test_macro_f1_opt": payload["test_validation_tuned_per_class_thresholds"]["macro_f1"],
            "test_macro_f1_0_5": payload["test_fixed_threshold_0_5"]["macro_f1"],
            "test_map": payload["test_validation_tuned_per_class_thresholds"]["macro_average_precision"],
        },
    )
    record_cli_run(out_dir, "build-ensemble", vars(args), input_hashes, status="completed")
    logger.info(
        "Built %d-seed ensemble -> MF1-opt=%.6f | MF1-0.5=%.6f | mAP=%.6f",
        len(seed_dirs),
        payload["test_validation_tuned_per_class_thresholds"]["macro_f1"],
        payload["test_fixed_threshold_0_5"]["macro_f1"],
        payload["test_validation_tuned_per_class_thresholds"]["macro_average_precision"],
    )
    return 0


def cmd_paired_stats(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    logger = setup_run_logger(out_dir, args.overwrite, ["paired_bootstrap_summary.csv", "per_class_mcnemar.csv"])

    base_dir = Path(args.baseline_dir)
    trt_dir = Path(args.treatment_dir)
    data_dir = Path(args.data_dir)

    test_df, test_ref_y, _ = load_raw_split(data_dir / "test.csv")
    test_ids = test_df["id"].tolist()
    test_texts = test_df["text"].tolist()

    input_hashes: dict[str, str] = {}
    loaded = {}
    for tag, d in (("baseline", base_dir), ("treatment", trt_dir)):
        tp_p, ty_p = d / "test_probs.npy", d / "test_targets.npy"
        tp = np.load(tp_p, allow_pickle=False)
        ty = np.load(ty_p, allow_pickle=False)
        validate_prob_target_arrays(tp, ty, expected_rows=2067)
        if not np.array_equal(ty, test_ref_y):
            raise AssertionError(f"{d} test_targets.npy mismatches canonical test.csv")
        id_p = d / "test_ids.json"
        if id_p.is_file() and list(map(str, json.loads(id_p.read_text(encoding="utf-8")))) != test_ids:
            raise AssertionError(f"{d} test_ids.json mismatches canonical test.csv order")
        th, th_src = load_thresholds_any(d)
        input_hashes[tp_p.as_posix()] = sha256_file(tp_p)
        input_hashes[th_src] = sha256_file(Path(th_src))
        loaded[tag] = {"probs": tp, "thresholds": th, "preds": (tp >= th.reshape(1, -1)).astype(np.int8)}

    mask_list, _ = _emoji_masks(test_texts)
    subsets = [
        ("full_test", np.ones(len(test_ref_y), dtype=bool)),
        ("emoji_present_emoji_list", mask_list),
        ("emoji_absent_emoji_list", ~mask_list),
    ]
    rows = []
    for sub_name, m_arr in subsets:
        res = paired_bootstrap_fast(
            test_ref_y[m_arr],
            loaded["baseline"]["preds"][m_arr],
            loaded["treatment"]["preds"][m_arr],
            iterations=args.iterations,
            seed=args.seed,
        )
        rows.append({"subset": sub_name, "baseline_dir": base_dir.as_posix(), "treatment_dir": trt_dir.as_posix(), **res})

    holm_centered = holm_bonferroni([r["p_two_sided_centered"] for r in rows])
    holm_tail = holm_bonferroni([r["p_two_sided_tail"] for r in rows])
    for row, hc, ht in zip(rows, holm_centered, holm_tail):
        row["holm_p_two_sided_centered"] = hc
        row["holm_p_two_sided_tail"] = ht
    pd.DataFrame(rows).to_csv(out_dir / "paired_bootstrap_summary.csv", index=False)

    mc_rows = []
    bp_mat, tp_mat = loaded["baseline"]["preds"], loaded["treatment"]["preds"]
    for c, lbl in enumerate(EMOTION_LABELS):
        b_ok = bp_mat[:, c] == test_ref_y[:, c]
        t_ok = tp_mat[:, c] == test_ref_y[:, c]
        b_only = int(np.logical_and(b_ok, ~t_ok).sum())
        t_only = int(np.logical_and(~b_ok, t_ok).sum())
        disc = b_only + t_only
        raw_p = exact_binom_two_sided_half(t_only, disc)
        mc_rows.append(
            {
                "label_id": c,
                "label": lbl,
                "baseline_correct_treatment_incorrect": b_only,
                "baseline_incorrect_treatment_correct": t_only,
                "discordant": disc,
                "raw_p_value": raw_p,
            }
        )
    mc_df = pd.DataFrame(mc_rows)
    mc_df["holm_adjusted_p_value"] = holm_bonferroni(mc_df["raw_p_value"].tolist())
    mc_df["reject_at_0_05"] = mc_df["holm_adjusted_p_value"] <= 0.05
    mc_df.to_csv(out_dir / "per_class_mcnemar.csv", index=False)

    record_cli_run(out_dir, "paired-stats", vars(args), input_hashes, status="completed")
    full_r = rows[0]
    logger.info(
        "Paired bootstrap (full_test): delta=%+.6f, 95%%CI=[%+.6f, %+.6f], p_centered=%.4g",
        full_r["delta"], full_r["ci_95_low"], full_r["ci_95_high"], full_r["p_two_sided_centered"],
    )
    return 0


def cmd_evaluate_checkpoint(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.output_dir)
    logger = setup_run_logger(out_dir, args.overwrite, ["checkpoint_inspection.json"])

    inspection = inspect_checkpoint(ckpt_path)
    cfg = {}
    if args.config:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    write_json(out_dir / "checkpoint_inspection.json", {"inspection": inspection, "config": cfg})

    input_hashes = {ckpt_path.as_posix(): inspection["sha256"]}
    if args.config:
        input_hashes[Path(args.config).as_posix()] = sha256_file(Path(args.config))

    if args.dry_run:
        record_cli_run(out_dir, "evaluate-checkpoint", vars(args), input_hashes, status="dry_run_validated")
        logger.info("Dry-run checkpoint inspection complete: %s (%s)", inspection["detected_architecture"], inspection["projection_layer_order"])
        return 0

    # Lazy import heavy ML stack only for live model evaluation
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import run_decisive_ablations as rda

    data_dir = Path(args.data_dir)
    model_cfg = cfg.get("model", {})
    prep_cfg = cfg.get("preprocessing", {})
    model_name = model_cfg.get("model_name", "uitnlp/visobert")
    max_length = int(model_cfg.get("max_length", 160))
    dropout = float(model_cfg.get("dropout", 0.2))
    replace_emoji = bool(prep_cfg.get("replace_emoji_with_text", True))
    proj_order = model_cfg.get("projection_order", inspection["projection_layer_order"])

    pattern_dict, emoji_dict, teen_dict = rda.load_preprocessing_resources(args.docs_dir)
    clean_fn = rda.build_clean_text_fn(pattern_dict, teen_dict, emoji_dict, replace_emoji_with_text=replace_emoji)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=bool(model_cfg.get("use_fast_tokenizer", False)))

    e2v = None
    use_emoji = inspection["projection_layer_order"] != "none"
    if use_emoji:
        from gensim.models import KeyedVectors

        e2v = KeyedVectors.load_word2vec_format(str(args.emoji2vec_path), binary=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_key = inspection["state_dict_key"]
    raw_sd = raw_ckpt[sd_key] if sd_key else raw_ckpt
    cleaned_sd = {str(k).removeprefix("module.").removeprefix("model."): v for k, v in raw_sd.items()}

    if not use_emoji:
        class _EvalTextModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                ac = AutoConfig.from_pretrained(model_name)
                if "bert." in next(iter(cleaned_sd.keys()), ""):
                    self.bert = AutoModel.from_pretrained(model_name, config=ac)
                else:
                    self.backbone = AutoModel.from_pretrained(model_name, config=ac)
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(int(ac.hidden_size), NUM_LABELS)

            def forward(self, input_ids, attention_mask, **kwargs):
                enc = getattr(self, "bert", getattr(self, "backbone", None))
                out = enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                if model_cfg.get("pooling", "cls") == "masked_mean":
                    m = attention_mask.unsqueeze(-1).float()
                    h = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
                else:
                    h = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
                return self.classifier(self.dropout(h)), h

        model = _EvalTextModel()
    else:
        class _EvalEmojiModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                ac = AutoConfig.from_pretrained(model_name)
                if any(k.startswith("bert.") for k in cleaned_sd):
                    self.bert = AutoModel.from_pretrained(model_name, config=ac)
                elif any(k.startswith("text_encoder.") for k in cleaned_sd):
                    self.text_encoder = AutoModel.from_pretrained(model_name, config=ac)
                else:
                    self.backbone = AutoModel.from_pretrained(model_name, config=ac)
                hidden = int(ac.hidden_size)
                if proj_order == "linear_layernorm_gelu":
                    self.emoji_projection = nn.Sequential(nn.Linear(300, hidden), nn.LayerNorm(hidden), nn.GELU())
                else:
                    self.emoji_projection = nn.Sequential(nn.Linear(300, hidden), nn.GELU(), nn.LayerNorm(hidden))
                self.fusion = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, NUM_LABELS))

            def forward(self, input_ids, attention_mask, emoji_vectors=None):
                enc = getattr(self, "bert", getattr(self, "text_encoder", getattr(self, "backbone", None)))
                out = enc(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                m = attention_mask.unsqueeze(-1).float()
                h_text = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)
                if emoji_vectors is None:
                    emoji_vectors = torch.zeros(h_text.size(0), 300, device=h_text.device)
                h_emoji = self.emoji_projection(emoji_vectors.float())
                return self.fusion(torch.cat([h_text, h_emoji], dim=1)), h_text

        model = _EvalEmojiModel()

    model.load_state_dict(cleaned_sd, strict=True)
    model.to(device)

    val_df_raw, val_ref_y, _ = load_raw_split(data_dir / "val.csv")
    test_df_raw, test_ref_y, _ = load_raw_split(data_dir / "test.csv")
    val_df = rda.load_split_csv(data_dir / "val.csv", clean_fn)
    test_df = rda.load_split_csv(data_dir / "test.csv", clean_fn)

    val_ds = rda.AblationDataset(val_df, tokenizer, max_length=max_length, e2v=e2v, use_emoji_vectors=use_emoji)
    test_ds = rda.AblationDataset(test_df, tokenizer, max_length=max_length, e2v=e2v, use_emoji_vectors=use_emoji)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    val_probs, val_t = rda.predict_probs(model, val_loader, device)
    test_probs, test_t = rda.predict_probs(model, test_loader, device)
    np.save(out_dir / "val_probs.npy", val_probs.astype(np.float32), allow_pickle=False)
    np.save(out_dir / "val_targets.npy", val_ref_y, allow_pickle=False)
    np.save(out_dir / "test_probs.npy", test_probs.astype(np.float32), allow_pickle=False)
    np.save(out_dir / "test_targets.npy", test_ref_y, allow_pickle=False)
    write_json(out_dir / "val_ids.json", val_df_raw["id"].tolist())
    write_json(out_dir / "test_ids.json", test_df_raw["id"].tolist())

    _write_metrics_bundle(
        out_dir,
        val_probs=val_probs,
        val_targets=val_ref_y,
        test_probs=test_probs,
        test_targets=test_ref_y,
        test_texts=test_df_raw["text"].tolist(),
    )
    record_cli_run(out_dir, "evaluate-checkpoint", vars(args), input_hashes, status="completed")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    exp_id = str(cfg.get("experiment_id", cfg_path.stem))
    out_dir = Path(args.output_dir) / exp_id / f"seed_{args.seed}"
    logger = setup_run_logger(out_dir, args.overwrite, ["frozen_config.json", "best_checkpoint.pt", "metrics_exact.json"])

    data_dir = Path(args.data_dir)
    input_hashes = {cfg_path.as_posix(): sha256_file(cfg_path)}
    for split_file in ("train.csv", "val.csv", "test.csv"):
        p = data_dir / split_file
        if not p.is_file():
            raise FileNotFoundError(f"Missing required dataset split {p}")
        input_hashes[p.as_posix()] = sha256_file(p)

    frozen = {"experiment_id": exp_id, "seed": int(args.seed), "config": cfg, "input_sha256": input_hashes}
    write_json(out_dir / "frozen_config.json", frozen)

    if args.dry_run:
        record_cli_run(out_dir, "train", vars(args), input_hashes, status="dry_run_validated")
        logger.info("Dry-run training validation PASSED for %s seed=%d -> %s", exp_id, args.seed, out_dir)
        return 0

    # Live training dispatch via scripts/run_decisive_ablations primitives
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import run_decisive_ablations as rda
    from c3_clean.losses import AsymmetricLoss, effective_number_class_weights

    model_cfg = cfg["model"]
    prep_cfg = cfg["preprocessing"]
    loss_cfg = cfg["loss"]
    trn_cfg = cfg["training"]

    rda.set_seed(int(args.seed))
    pattern_dict, emoji_dict, teen_dict = rda.load_preprocessing_resources(args.docs_dir)
    clean_fn = rda.build_clean_text_fn(
        pattern_dict,
        teen_dict,
        emoji_dict,
        replace_emoji_with_text=bool(prep_cfg.get("replace_emoji_with_text", True)),
    )
    train_df = rda.load_split_csv(data_dir / "train.csv", clean_fn)
    val_df = rda.load_split_csv(data_dir / "val.csv", clean_fn)
    test_df = rda.load_split_csv(data_dir / "test.csv", clean_fn)
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"], use_fast=bool(model_cfg.get("use_fast_tokenizer", False)))

    use_emoji = bool(model_cfg.get("use_emoji_branch", False))
    e2v = None
    if use_emoji:
        from gensim.models import KeyedVectors

        e2v = KeyedVectors.load_word2vec_format(str(args.emoji2vec_path), binary=True)

    train_targets = np.stack(train_df["multi_hot"].to_list(), axis=0)
    if loss_cfg["type"] == "weighted_bce":
        pos_weight = rda.compute_pos_weight(train_targets)
    elif loss_cfg["type"] == "asl_cb":
        # Note: train_single_seed uses BCEWithLogitsLoss; keep explicit error if ASL+CB live dispatch needed
        raise NotImplementedError(
            "For B-A3 / ASL+CB training on Kaggle T4 x2, use scripts/strategy_b_campaign.py or notebooks/EmoViS_Strategy_B_T4x2.ipynb."
        )
    else:
        raise ValueError(f"Unsupported loss type: {loss_cfg['type']}")

    model_cls = rda.EmojiBranchModel if use_emoji else rda.BaselineModel
    model_kwargs = {"model_name": model_cfg["model_name"], "num_labels": NUM_LABELS, "dropout": float(model_cfg.get("dropout", 0.2))}
    if use_emoji:
        model_kwargs["emoji_dim"] = int(model_cfg.get("emoji_dim", 300))

    metrics = rda.train_single_seed(
        experiment_name=exp_id,
        seed=int(args.seed),
        model_cls=model_cls,
        model_kwargs=model_kwargs,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        tokenizer=tokenizer,
        pos_weight=pos_weight,
        output_dir=out_dir.parent,
        max_length=int(model_cfg.get("max_length", 160)),
        batch_size=int(trn_cfg.get("batch_size", 32)),
        eval_batch_size=int(trn_cfg.get("eval_batch_size", 64)),
        num_workers=0,
        epochs=int(trn_cfg.get("epochs", 12)),
        lr=float(trn_cfg.get("learning_rate", 5e-5)),
        weight_decay=float(trn_cfg.get("weight_decay", 0.01)),
        warmup_epochs=float(trn_cfg.get("warmup_epochs", 1.0)),
        patience=int(trn_cfg.get("early_stopping_patience", 3)),
        grad_clip=float(trn_cfg.get("gradient_clip_norm", 1.0)),
        e2v=e2v,
        use_emoji_vectors=use_emoji,
    )
    record_cli_run(out_dir, "train", vars(args), input_hashes, status="completed")
    logger.info("Live training finished: %s", json.dumps(metrics))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_vd = sub.add_parser("validate-data", help="Validate ViGoEmotions splits, hashes, and Emoji2Vec coverage")
    p_vd.add_argument("--data-dir", default="data/vigoemotions")
    p_vd.add_argument("--docs-dir", default="docs")
    p_vd.add_argument("--emoji2vec-path", default="data/emoji2vec.bin")
    p_vd.add_argument("--output-dir", required=True)
    p_vd.add_argument("--overwrite", action="store_true")
    p_vd.set_defaults(func=cmd_validate_data)

    p_va = sub.add_parser("validate-artifacts", help="Validate saved prediction arrays, IDs, thresholds, and checkpoint")
    p_va.add_argument("--bundle-dir", required=True)
    p_va.add_argument("--data-dir", default="data/vigoemotions")
    p_va.add_argument("--output-dir", required=True)
    p_va.add_argument("--overwrite", action="store_true")
    p_va.set_defaults(func=cmd_validate_artifacts)

    p_cm = sub.add_parser("compute-metrics", help="Fit validation thresholds and compute exact test/subgroup metrics")
    p_cm.add_argument("--val-probs", required=True)
    p_cm.add_argument("--val-targets", required=True)
    p_cm.add_argument("--test-probs", required=True)
    p_cm.add_argument("--test-targets", required=True)
    p_cm.add_argument("--data-dir", default="data/vigoemotions")
    p_cm.add_argument("--output-dir", required=True)
    p_cm.add_argument("--overwrite", action="store_true")
    p_cm.set_defaults(func=cmd_compute_metrics)

    p_be = sub.add_parser("build-ensemble", help="Construct a validated probability ensemble from seed directories")
    p_be.add_argument("--seed-dirs", nargs="+", required=True)
    p_be.add_argument("--data-dir", default="data/vigoemotions")
    p_be.add_argument("--output-dir", required=True)
    p_be.add_argument("--overwrite", action="store_true")
    p_be.set_defaults(func=cmd_build_ensemble)

    p_ps = sub.add_parser("paired-stats", help="Run paired comment-level bootstrap and Holm-Bonferroni McNemar tests")
    p_ps.add_argument("--baseline-dir", required=True)
    p_ps.add_argument("--treatment-dir", required=True)
    p_ps.add_argument("--data-dir", default="data/vigoemotions")
    p_ps.add_argument("--iterations", type=int, default=10000)
    p_ps.add_argument("--seed", type=int, default=42)
    p_ps.add_argument("--output-dir", required=True)
    p_ps.add_argument("--overwrite", action="store_true")
    p_ps.set_defaults(func=cmd_paired_stats)

    p_ev = sub.add_parser("evaluate-checkpoint", aliases=["predict"], help="Inspect or run val/test prediction from a .pt checkpoint")
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--config", default=None)
    p_ev.add_argument("--data-dir", default="data/vigoemotions")
    p_ev.add_argument("--docs-dir", default="docs")
    p_ev.add_argument("--emoji2vec-path", default="data/emoji2vec.bin")
    p_ev.add_argument("--output-dir", required=True)
    p_ev.add_argument("--dry-run", action="store_true")
    p_ev.add_argument("--overwrite", action="store_true")
    p_ev.set_defaults(func=cmd_evaluate_checkpoint)

    p_tr = sub.add_parser("train", help="Config-driven single-seed training (supports --dry-run)")
    p_tr.add_argument("--config", required=True)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--data-dir", default="data/vigoemotions")
    p_tr.add_argument("--docs-dir", default="docs")
    p_tr.add_argument("--emoji2vec-path", default="data/emoji2vec.bin")
    p_tr.add_argument("--output-dir", required=True)
    p_tr.add_argument("--dry-run", action="store_true")
    p_tr.add_argument("--overwrite", action="store_true")
    p_tr.set_defaults(func=cmd_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
