"""Approved Strategy B: owner-run Kaggle preflight, nine-run campaign, CPU finalizer.

The notebook bundles the unchanged decisive-runner definitions as strategy_b_legacy.
No training or inference happens on import. Failed attempts are never resumed.
"""
from __future__ import annotations

import ast
import datetime as dt
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

CAMPAIGN = "emovis_strategy_b_v1"
SEEDS = (42, 1, 7)
CELLS = ("B-C0", "B-C1", "B-A3")
SETTINGS = {
    "model": "uitnlp/visobert", "rows": {"train": 16531, "val": 2066, "test": 2067},
    "max_length": 160, "train_batch": 32, "eval_batch": 64, "dropout": 0.2,
    "lr": 5e-5, "weight_decay": 0.01, "max_epochs": 12, "warmup_epochs": 1,
    "adamw_betas": [0.9, 0.999], "adamw_eps": 1e-8, "loss_reduction": "mean", "asl_eps": 1e-8,
    "patience": 3, "gradient_clip": 1.0, "precision": "fp32", "num_workers": 0,
    "gamma_positive": 0.0, "gamma_negative": 4.0, "asl_clip": 0.05, "cb_beta": 0.999,
    "checkpoint_metric": "validation_macro_f1_at_0.5", "checkpoint_tie": "earliest_epoch",
    "threshold_grid": "np.arange(0.05,0.95,0.01)", "threshold_clip": [0.15, 0.85],
    "threshold_low_support": 10, "threshold_low_support_value": 0.5,
    "threshold_tie": "first_strict_improvement_ascending_grid", "comparison": ">=",
    "topology": "one_process_DataParallel_device_ids_0_1_gather_before_loss",
    "detector": "bool(emoji.emoji_list(raw_text)); emoji==2.15.0; Unicode sequences only",
    "branch_extraction": "legacy codepoint membership in emoji.EMOJI_DATA; exact-key lookup; OOV zeros included in mean",
    "macro_label_policy": "all_28_labels; undefined F1 and absent-positive AP are zero",
    "bootstrap_iterations": 10000, "bootstrap_seed": 42, "std_ddof": 1,
    "bootstrap_test": "two-sided centered paired comment bootstrap, fixed validation thresholds",
    "holm_family": ["full_B-C1_minus_B-C0", "full_B-A3_minus_B-C0",
                    "emoji_B-C1_minus_B-C0", "nonemoji_B-C1_minus_B-C0"],
    "minimum_checkpoint_free_bytes": 1073741824,
}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def packages():
    result = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            key = name.lower().replace("_", "-").replace(".", "-")
            if key in result and result[key] != dist.version:
                raise RuntimeError(f"Conflicting installed versions: {key}")
            result[key] = dist.version
    return dict(sorted(result.items()))


def command_output(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def array_hash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode() + canonical(list(a.shape)).encode() + a.tobytes()).hexdigest()


def load_frames(data_dir):
    """Read original bytes; retain every row and use the legacy multi-hot semantics."""
    import pandas as pd
    import strategy_b_legacy as legacy
    frames, targets, inventory = {}, {}, {}
    for split, expected_n in SETTINGS["rows"].items():
        path = Path(data_dir) / f"{split}.csv"
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not {"id", "text", "labels"}.issubset(frame.columns) or len(frame) != expected_n:
            raise ValueError(f"Invalid {split} columns/count: {list(frame.columns)}, {len(frame)}")
        if (frame.id == "").any() or frame.id.duplicated().any() or (frame.text == "").any():
            raise ValueError(f"{split}: empty/repeated IDs or empty raw text; no rows were dropped")
        label_lists, repeated = [], []
        for row_id, cell in zip(frame.id, frame.labels):
            labels = ast.literal_eval(cell)
            if not isinstance(labels, (list, tuple)) or not labels or any(type(x) is not int or x not in range(28) for x in labels):
                raise ValueError(f"Invalid label cell in {split}, ID={row_id}")
            if len(labels) != len(set(labels)):
                repeated.append(str(row_id))
            label_lists.append(labels)
        y = np.stack([legacy.to_multi_hot(x) for x in label_lists]).astype(np.int8)
        frames[split], targets[split] = frame, y
        inventory[split] = {"sha256": sha(path), "rows": len(frame), "ordered_ids_sha256": digest(frame.id.tolist()),
                            "targets_sha256": array_hash(y), "label_supports": y.sum(0).tolist(),
                            "repeated_label_ids": repeated,
                            "repeated_label_policy": "existing binary multi-hot semantics; CSV unchanged"}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(frames[left].id) & set(frames[right].id):
            raise ValueError(f"Stable IDs overlap between {left} and {right}")
    if np.any(targets["train"].sum(0) == 0):
        raise ValueError("At least one label has no positive training examples")
    return frames, targets, inventory


def discover_data(override=None):
    if override:
        return Path(override)
    roots = [p.parent for p in Path("/kaggle/input").rglob("train.csv")
             if (p.parent / "val.csv").is_file() and (p.parent / "test.csv").is_file()]
    if len(roots) != 1:
        raise ValueError(f"Set DATA_DIR explicitly; found {len(roots)} candidate roots: {[str(p) for p in roots]}")
    return roots[0]


def preflight(bundle_dir, data_dir=None, reference_contract=None, model_revision=None):
    """Freeze data/subsets/environment and download a pinned snapshot; no model forward."""
    import emoji
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer
    import strategy_b_legacy as legacy
    bundle = Path(bundle_dir)
    root = Path("/kaggle/working") / CAMPAIGN / ("session_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "preflight_status.json", {"status": "STARTED", "at": now(), "model_evaluations": 0})
    try:
        reference = read_json(reference_contract) if reference_contract else None
        data = discover_data(data_dir)
        frames, targets, data_info = load_frames(data)
        label_mapping = read_json(bundle / "docs" / "label_dict.json")
        if label_mapping != {str(i): name for i, name in enumerate(legacy.EMOTION_LABELS)}:
            raise ValueError("Embedded label mapping differs from the executed 28-label order")
        subset = np.asarray([bool(emoji.emoji_list(x)) for x in frames["test"].text], dtype=bool)
        for split in SETTINGS["rows"]:
            np.save(root / f"{split}_ids.npy", frames[split].id.to_numpy(dtype=str), allow_pickle=False)
            np.save(root / f"{split}_targets.npy", targets[split], allow_pickle=False)
        np.save(root / "test_has_emoji.npy", subset, allow_pickle=False)
        subset_info = {"detector": SETTINGS["detector"], "n": int(subset.sum()), "total": len(subset),
                       "percent": float(100 * subset.mean()), "membership_sha256": array_hash(subset),
                       "paper_table1_percent_unchanged": 26.03, "difference_percentage_points": float(100 * subset.mean() - 26.03)}
        write_json(root / "subset_frozen_before_scores.json", subset_info)
        write_json(root / "data_inventory.json", data_info)
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if len(names) != 2 or any("T4" not in name for name in names):
            raise RuntimeError(f"Require exactly two T4 GPUs; observed {names}")
        pins = {"transformers": "4.52.4", "tokenizers": "0.21.4", "emoji": "2.15.0", "gensim": "4.4.0", "sentencepiece": "0.2.0"}
        installed = packages()
        for name, version in pins.items():
            if installed.get(name) != version:
                raise RuntimeError(f"Package mismatch {name}: expected {version}, observed {installed.get(name)}")
        for module_name, dist_name in (("numpy", "numpy"), ("pandas", "pandas"), ("torch", "torch"),
                                       ("transformers", "transformers"), ("sklearn", "scikit-learn"),
                                       ("emoji", "emoji"), ("gensim", "gensim")):
            imported = str(importlib.import_module(module_name).__version__)
            if imported != installed.get(dist_name):
                raise RuntimeError(f"Loaded/installed versions differ for {module_name}; restart Python")
        revision = reference["model_revision"] if reference else model_revision
        if not revision:
            revision = HfApi().model_info(SETTINGS["model"], revision="main").sha
        if len(revision) != 40 or any(x not in "0123456789abcdef" for x in revision):
            raise ValueError("An immutable 40-character model commit SHA is required")
        snapshot = Path(snapshot_download(SETTINGS["model"], revision=revision,
                                         allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"]))
        AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
        architectures = []
        for cell in CELLS:
            cls = legacy.BaselineModel if cell == "B-C0" else legacy.EmojiBranchModel
            module = cls(model_name=str(snapshot), num_labels=28, dropout=SETTINGS["dropout"])
            if not isinstance(module.pooling, legacy.MaskedMeanPooling):
                raise RuntimeError(f"{cell}: pooling differs")
            if cell != "B-C0":
                if [type(x).__name__ for x in module.emoji_projection] != ["Linear", "GELU", "LayerNorm"]:
                    raise RuntimeError(f"{cell}: projection order differs")
                if [type(x).__name__ for x in module.fusion] != ["Linear", "GELU", "Dropout", "Linear"]:
                    raise RuntimeError(f"{cell}: fusion order differs")
            architectures.append({"cell": cell, "class": cls.__name__, "representation": str(module),
                                  "verification": "CPU constructor inspection only; no model forward"})
            del module
            gc.collect()
        write_json(root / "architecture_constructor_checks.json", architectures)
        model_files = {str(p.relative_to(snapshot)): sha(p) for p in sorted(snapshot.rglob("*")) if p.is_file()}
        for relative in model_files:
            if Path(relative).suffix in (".json", ".txt", ".model"):
                target = root / "model_tokenizer_metadata" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(snapshot / relative, target)
        source_files = {str(p.relative_to(bundle)): sha(p) for p in sorted(bundle.rglob("*"))
                        if p.is_file() and "__pycache__" not in p.parts}
        contract = {"campaign": CAMPAIGN, "settings": SETTINGS, "labels": list(legacy.EMOTION_LABELS),
                    "packages": installed, "python": platform.python_version(), "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(), "gpu_names": names,
                    "driver": command_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                    "data": data_info, "subset": subset_info, "model_revision": revision,
                    "model_files": model_files, "source_files": source_files}
        write_json(root / "contract.json", contract)
        contract_sha = digest(contract)
        (root / "contract.sha256").write_text(contract_sha + "\n", encoding="utf-8")
        (root / "requirements_observed.txt").write_text(command_output([sys.executable, "-m", "pip", "freeze", "--all"]) + "\n", encoding="utf-8")
        (root / "nvidia-smi.txt").write_text(command_output(["nvidia-smi"]), encoding="utf-8")
        write_json(root / "runtime_environment.json", {"python": sys.version, "platform": platform.platform(),
                   "machine": platform.machine(), "libc": list(platform.libc_ver()),
                   "os_release": Path("/etc/os-release").read_text() if Path("/etc/os-release").is_file() else None,
                   "torch": str(torch.__version__), "cuda": torch.version.cuda, "packages": installed,
                   "gpu_count": len(names), "gpu_names": names, "topology": SETTINGS["topology"], "recorded": now()})
        numbered_source = []
        for obj in (legacy.MaskedMeanPooling, legacy.BaselineModel, legacy.EmojiBranchModel):
            lines, start = inspect.getsourcelines(obj)
            numbered_source.append("\n".join(f"strategy_b_legacy.py:{start + i}: {line.rstrip()}" for i, line in enumerate(lines)))
        (root / "architecture_source.txt").write_text("\n\n".join(numbered_source), encoding="utf-8")
        shutil.copytree(bundle, root / "source", ignore=shutil.ignore_patterns("__pycache__"))
        if reference is not None and canonical(reference) != canonical(contract):
            changed = [key for key in contract if canonical(contract[key]) != canonical(reference.get(key))]
            raise RuntimeError(f"Reference contract mismatch, no training allowed: {changed}")
        ctx = {"root": str(root), "bundle": str(bundle), "data_dir": str(data), "snapshot": str(snapshot),
               "contract_sha256": contract_sha, "reference_verified": reference is not None}
        write_json(root / "context.json", ctx)
        write_json(root / "preflight_status.json", {"status": "READY_FOR_OWNER_REVIEW", "at": now(), "model_evaluations": 0})
        print("Preflight folder:", root)
        print("Contract SHA256:", contract_sha)
        print("Frozen emoji subset:", subset_info)
        print("Review contract.json, requirements_observed.txt, data_inventory.json and architecture_source.txt before GO.")
        return ctx
    except BaseException:
        write_json(root / "preflight_status.json", {"status": "FAILED", "at": now(), "model_evaluations": 0,
                                                    "error": traceback.format_exc()})
        print("Preflight failed; evidence retained in", root)
        raise


def validate_arrays(probs, targets):
    if probs.shape != targets.shape or probs.ndim != 2 or probs.shape[1] != 28:
        raise ValueError("Probability/target shape mismatch")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)) or not np.isin(targets, (0, 1)).all():
        raise ValueError("Non-finite/invalid probability or nonbinary target")


def macro_f1(y, pred):
    tp = np.logical_and(y == 1, pred == 1).sum(0)
    fp = np.logical_and(y == 0, pred == 1).sum(0)
    fn = np.logical_and(y == 1, pred == 0).sum(0)
    den = 2 * tp + fp + fn
    return float(np.divide(2 * tp, den, out=np.zeros(28, dtype=float), where=den != 0).mean())


def metrics(probs, y, thresholds):
    from sklearn.metrics import average_precision_score
    validate_arrays(probs, y)
    if len(y) == 0:
        raise ValueError("Empty evaluation subset")
    pred = probs >= thresholds
    tp = np.logical_and(y == 1, pred).sum()
    den = y.sum() + pred.sum()
    aps = [float(average_precision_score(y[:, k], probs[:, k])) if y[:, k].sum() else 0.0 for k in range(28)]
    return {"MF1-opt": macro_f1(y, pred), "MF1-0.5": macro_f1(y, probs >= 0.5),
            "Micro-F1": float(2 * tp / den) if den else 0.0, "mAP": float(np.mean(aps))}


def checksum_tree(root):
    root = Path(root)
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "checksums.json" and "__pycache__" not in p.parts}


def run_one(ctx, cell, seed):
    """Train one approved cell once; caller launches a fresh seeded process."""
    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    import strategy_b_legacy as legacy
    from strategy_b_losses import AsymmetricLoss, effective_number_class_weights
    run_start = time.perf_counter()
    if cell not in CELLS or seed not in SEEDS:
        raise ValueError("Unapproved cell or seed")
    root = Path(ctx["root"])
    authorization = read_json(root / "TRAINING_ATTEMPT_STARTED.json")
    if authorization.get("approved_sha") != ctx["contract_sha256"] or seed not in authorization.get("seeds", []):
        raise RuntimeError("The owner GO record does not authorize this seed/contract")
    contract = read_json(root / "contract.json")
    if digest(contract) != ctx["contract_sha256"] or packages() != contract["packages"]:
        raise RuntimeError("Environment/contract changed after preflight")
    run_dir = root / "runs" / f"{cell}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"campaign": CAMPAIGN, "cell": cell, "seed": seed, "started": now(), "status": "RUNNING",
                "contract_sha256": ctx["contract_sha256"], "model_revision": contract["model_revision"],
                "source_files": contract["source_files"]}
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "config.json", {"cell": cell, "seed": seed, "settings": SETTINGS,
               "emoji_branch": cell != "B-C0", "loss": "ASL" if cell == "B-A3" else "weighted_BCE",
               "cb_positive_term_weights": cell == "B-A3"})
    try:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        observed_gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if observed_gpu != contract["gpu_names"]:
            raise RuntimeError("GPU allocation changed after preflight")
        frames, targets, inv = load_frames(ctx["data_dir"])
        if canonical(inv) != canonical(contract["data"]):
            raise RuntimeError("Input changed after preflight")
        for relative, expected_hash in contract["source_files"].items():
            if sha(Path(ctx["bundle"]) / relative) != expected_hash:
                raise RuntimeError(f"Bundled source changed: {relative}")
        for relative, expected_hash in contract["model_files"].items():
            if sha(Path(ctx["snapshot"]) / relative) != expected_hash:
                raise RuntimeError(f"Model/tokenizer file changed: {relative}")
        patterns, emoji_dict, teen_dict = legacy.load_preprocessing_resources(str(Path(ctx["bundle"]) / "docs"))
        clean = legacy.build_clean_text_fn(patterns, teen_dict, emoji_dict, replace_emoji_with_text=True)
        tokenizer = AutoTokenizer.from_pretrained(ctx["snapshot"], local_files_only=True, trust_remote_code=False)
        from gensim.models import KeyedVectors
        e2v = KeyedVectors.load_word2vec_format(str(Path(ctx["bundle"]) / "emoji2vec.bin"), binary=True)
        if e2v.vector_size != 300 or not np.isfinite(e2v.vectors).all():
            raise ValueError("Invalid fixed Emoji2Vec artifact")

        class EncodedDataset(Dataset):
            def __init__(self, split):
                raw = frames[split].text.tolist()
                normalized = [clean(x) for x in raw]
                self.tokens = tokenizer(normalized, truncation=True, padding="max_length",
                                        max_length=SETTINGS["max_length"], return_tensors="pt")
                self.y = torch.tensor(targets[split], dtype=torch.float32)
                old_ds = legacy.AblationDataset.__new__(legacy.AblationDataset)
                old_ds.e2v, old_ds.emoji_dim = e2v, 300
                self.vectors = torch.from_numpy(np.stack([old_ds._get_emoji_vector(legacy.extract_emojis(x)) for x in raw]))
            def __len__(self):
                return len(self.y)
            def __getitem__(self, i):
                return {"input_ids": self.tokens["input_ids"][i], "attention_mask": self.tokens["attention_mask"][i],
                        "emoji_vectors": self.vectors[i], "labels": self.y[i]}

        datasets = {split: EncodedDataset(split) for split in SETTINGS["rows"]}
        generator = torch.Generator().manual_seed(seed)
        loaders = {split: DataLoader(ds, batch_size=SETTINGS["train_batch"] if split == "train" else SETTINGS["eval_batch"],
                                    shuffle=split == "train", drop_last=False, num_workers=SETTINGS["num_workers"],
                                    generator=generator if split == "train" else None, pin_memory=True)
                   for split, ds in datasets.items()}
        cls = legacy.BaselineModel if cell == "B-C0" else legacy.EmojiBranchModel
        base = cls(model_name=ctx["snapshot"], num_labels=28, dropout=SETTINGS["dropout"])
        if not isinstance(base.pooling, legacy.MaskedMeanPooling):
            raise RuntimeError("Pooling mismatch")
        if cell != "B-C0":
            if [type(x).__name__ for x in base.emoji_projection] != ["Linear", "GELU", "LayerNorm"]:
                raise RuntimeError("Projection order mismatch")
            if [type(x).__name__ for x in base.fusion] != ["Linear", "GELU", "Dropout", "Linear"]:
                raise RuntimeError("Fusion order mismatch")
        write_json(run_dir / "executed_architecture.json", {"class": cls.__name__, "class_source": inspect.getsource(cls),
                    "pooling_source": inspect.getsource(legacy.MaskedMeanPooling), "module_repr": str(base)})
        base = base.to("cuda:0", dtype=torch.float32)
        model = nn.DataParallel(base, device_ids=[0, 1], output_device=0)
        counts = targets["train"].sum(0).astype(np.float64)
        if cell != "B-A3":
            weights = ((len(targets["train"]) - counts) / counts).astype(np.float32)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device="cuda:0"), reduction=SETTINGS["loss_reduction"])
        else:
            weights = effective_number_class_weights(targets["train"], beta=SETTINGS["cb_beta"])
            loss_fn = AsymmetricLoss(gamma_negative=SETTINGS["gamma_negative"], gamma_positive=SETTINGS["gamma_positive"],
                                    probability_clip=SETTINGS["asl_clip"], eps=SETTINGS["asl_eps"],
                                    positive_class_weights=torch.tensor(weights, device="cuda:0")).to("cuda:0")
        np.save(run_dir / "training_label_weights.npy", weights, allow_pickle=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"],
                                     betas=tuple(SETTINGS["adamw_betas"]), eps=SETTINGS["adamw_eps"])
        scheduler = get_linear_schedule_with_warmup(optimizer, len(loaders["train"]) * SETTINGS["warmup_epochs"],
                                                    len(loaders["train"]) * SETTINGS["max_epochs"])

        @torch.no_grad()
        def predict(split):
            model.eval()
            probabilities = []
            for batch in loaders[split]:
                inputs = {k: batch[k].to("cuda:0", non_blocking=True) for k in ("input_ids", "attention_mask")}
                if cell != "B-C0":
                    inputs["emoji_vectors"] = batch["emoji_vectors"].to("cuda:0", non_blocking=True)
                logits, _ = model(**inputs)
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
            p = np.concatenate(probabilities)
            validate_arrays(p, targets[split])
            return p

        best, bad, best_path, history = -1.0, 0, None, []
        torch.cuda.synchronize(); start = time.perf_counter()
        for epoch in range(1, SETTINGS["max_epochs"] + 1):
            model.train(); loss_sum, examples = 0.0, 0
            for batch in loaders["train"]:
                optimizer.zero_grad(set_to_none=True)
                inputs = {k: batch[k].to("cuda:0", non_blocking=True) for k in ("input_ids", "attention_mask")}
                if cell != "B-C0":
                    inputs["emoji_vectors"] = batch["emoji_vectors"].to("cuda:0", non_blocking=True)
                logits, _ = model(**inputs)
                loss = loss_fn(logits, batch["labels"].to("cuda:0", non_blocking=True))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS["gradient_clip"], error_if_nonfinite=True)
                optimizer.step(); scheduler.step()
                batch_n = len(logits); loss_sum += float(loss.detach()) * batch_n; examples += batch_n
            val_probs = predict("val")
            score = macro_f1(targets["val"], val_probs >= 0.5)
            history.append({"epoch": epoch, "train_loss": loss_sum / examples, "val_MF1_0.5": score,
                            "train_examples": examples, "gradient_norm_last": float(norm)})
            pd.DataFrame([history[-1]]).to_csv(run_dir / "history.csv", mode="a", header=(epoch == 1), index=False)
            print(cell, seed, history[-1], flush=True)
            if score > best:
                best, bad = score, 0
                required = sum(p.numel() * p.element_size() for p in base.state_dict().values())
                if shutil.disk_usage(run_dir).free < required + SETTINGS["minimum_checkpoint_free_bytes"]:
                    raise RuntimeError("Insufficient disk to retain another immutable checkpoint; no automatic deletion")
                best_path = run_dir / f"checkpoint_epoch{epoch:02d}.pt"
                if best_path.exists():
                    raise FileExistsError(best_path)
                torch.save({"model_state_dict": base.state_dict(), "epoch": epoch, "seed": seed,
                            "cell": cell, "contract_sha256": ctx["contract_sha256"], "val_MF1_0.5": best}, best_path)
            else:
                bad += 1
            if bad >= SETTINGS["patience"]:
                break
        torch.cuda.synchronize(); train_seconds = time.perf_counter() - start
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        base.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint
        val_probs, test_probs = predict("val"), predict("test")
        thresholds = legacy.optimize_per_class_thresholds(val_probs, targets["val"])
        for split, p in (("val", val_probs), ("test", test_probs)):
            np.save(run_dir / f"{split}_probs.npy", p, allow_pickle=False)
            np.save(run_dir / f"{split}_targets.npy", targets[split], allow_pickle=False)
            np.save(run_dir / f"{split}_ids.npy", frames[split].id.to_numpy(dtype=str), allow_pickle=False)
        np.save(run_dir / "thresholds.npy", thresholds, allow_pickle=False)
        write_json(run_dir / "metrics.json", {"validation": metrics(val_probs, targets["val"], thresholds),
                                               "test": metrics(test_probs, targets["test"], thresholds)})
        manifest.update(status="COMPLETED", finished=now(), train_and_validation_seconds=train_seconds,
                        run_one_wall_seconds=time.perf_counter() - run_start,
                        best_checkpoint=best_path.name, best_epoch=int(best_path.stem[-2:]),
                        checkpoint_selection="fixed_0.5_validation_Macro_F1", gpu_count=2)
        write_json(run_dir / "run_manifest.json", manifest)
        write_json(run_dir / "checksums.json", checksum_tree(run_dir))
    except BaseException:
        manifest.update(status="FAILED", finished=now(), error=traceback.format_exc())
        write_json(run_dir / "run_manifest.json", manifest)
        write_json(run_dir / "checksums.json", checksum_tree(run_dir))
        raise


def train_session(ctx, session_seeds, go, approved_sha, available_gpu_hours, session_limit_hours,
                  no_other_sessions, prior_artifact_roots=()):
    if go != "GO" or approved_sha != ctx["contract_sha256"]:
        raise RuntimeError("Training disabled: review the preflight, enter GO and its exact contract SHA256")
    if tuple(session_seeds) not in ((42,), (1,), (7,), SEEDS):
        raise ValueError("Use [42], [1], [7], or the complete approved [42,1,7] list")
    if any(s != 42 for s in session_seeds) and not ctx["reference_verified"]:
        raise RuntimeError("Seed 1/7 requires the first session's contract.json as reference")
    upper_wall = 6.0 * len(session_seeds)
    if available_gpu_hours is None or not np.isfinite(float(available_gpu_hours)) or float(available_gpu_hours) < 2 * upper_wall:
        raise RuntimeError(f"Verify quota first: provisional upper bound for this session is {2 * upper_wall} allocated GPU-hours")
    if session_limit_hours is None or not np.isfinite(float(session_limit_hours)) or float(session_limit_hours) <= upper_wall or no_other_sessions is not True:
        raise RuntimeError("Confirm a session limit above the provisional wall bound plus setup, and no other active GPU sessions")
    root = Path(ctx["root"])
    existing = []
    for prior in prior_artifact_roots:
        if not Path(prior).is_dir():
            raise FileNotFoundError(prior)
        for path in Path(prior).rglob("run_manifest.json"):
            m = read_json(path)
            if m.get("campaign") == CAMPAIGN and m.get("seed") in session_seeds:
                existing.append(str(path))
    if existing:
        raise RuntimeError(f"Selected seed already has an attempt; no automatic retry: {existing}")
    with (root / "TRAINING_ATTEMPT_STARTED.json").open("x", encoding="utf-8") as f:
        json.dump({"seeds": session_seeds, "go_at": now(), "approved_sha": approved_sha}, f)
    write_json(root / "owner_session_plan.json", {"session_seeds": session_seeds, "available_gpu_hours_reported": available_gpu_hours,
               "session_limit_hours_reported": session_limit_hours, "no_other_active_sessions_reported": no_other_sessions,
               "prior_artifact_roots": list(prior_artifact_roots), "provisional_wall_upper_hours": upper_wall,
               "provisional_allocated_gpu_upper_hours": 2 * upper_wall, "accounting_confirmed_by_provider": False})
    for seed in session_seeds:
        for cell in CELLS:
            log_path = root / f"{cell}_seed{seed}.log"
            env = os.environ.copy(); env["PYTHONHASHSEED"] = str(seed)
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            args = [sys.executable, str(Path(ctx["bundle"]) / "strategy_b_campaign.py"), "train-one",
                    str(root / "context.json"), cell, str(seed)]
            print("Starting", cell, "seed", seed, "; full log:", log_path, flush=True)
            with log_path.open("x", encoding="utf-8") as log:
                result = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT)
            run_path = root / "runs" / f"{cell}_seed{seed}" / "run_manifest.json"
            event = {"cell": cell, "seed": seed, "exit_code": result.returncode, "at": now()}
            with (root / "results_ledger.jsonl").open("a", encoding="utf-8") as f:
                f.write(canonical(event) + "\n")
            if result.returncode or not run_path.is_file() or read_json(run_path)["status"] != "COMPLETED":
                raise RuntimeError(f"Run failed or interrupted: {cell}, seed={seed}; no remaining runs started; inspect {log_path}")
            print("Completed", cell, seed, flush=True)
    print("Session complete. Preserve this entire output before starting a new session. Do not Save & Run All again.")


def paired_bootstrap(y, baseline, treatment, iterations=10000, seed=42):
    if y.shape != baseline.shape or y.shape != treatment.shape or not len(y):
        raise ValueError("Invalid paired bootstrap shapes")
    delta = macro_f1(y, treatment) - macro_f1(y, baseline)
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations)
    for i in range(iterations):
        idx = rng.integers(0, len(y), size=len(y))
        draws[i] = macro_f1(y[idx], treatment[idx]) - macro_f1(y[idx], baseline[idx])
    centered = draws - delta
    p = float((1 + np.count_nonzero(np.abs(centered) >= abs(delta))) / (iterations + 1))
    return {"delta": delta, "ci95_low": float(np.percentile(draws, 2.5)), "ci95_high": float(np.percentile(draws, 97.5)),
            "p_two_sided_centered_bootstrap": p, "resamples": iterations, "bootstrap_seed": seed,
            "unit": "paired_test_comment", "thresholds": "fixed_from_full_validation", "ci": "marginal_percentile_95"}, draws


def holm(values):
    raw = np.asarray(values, dtype=float)
    order = np.argsort(raw, kind="stable")
    corrected = np.empty(len(raw)); previous = 0.0
    for rank, idx in enumerate(order):
        previous = max(previous, min(1.0, (len(raw) - rank) * raw[idx]))
        corrected[idx] = previous
    return corrected


def analyze(artifact_roots, output_parent="/kaggle/working"):
    """CPU only: require all nine aligned new-campaign artifacts, never infer missing outputs."""
    import pandas as pd
    import strategy_b_legacy as legacy
    root = Path(output_parent) / ("strategy_b_analysis_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    runs, contract, subset = {}, None, None
    for parent in artifact_roots:
        if not Path(parent).is_dir():
            raise FileNotFoundError(parent)
        for path in Path(parent).rglob("run_manifest.json"):
            m = read_json(path)
            if m.get("campaign") != CAMPAIGN:
                continue
            key = (m["cell"], m["seed"])
            if key in runs:
                raise RuntimeError(f"Duplicate run identity {key}; no best-run selection")
            if key not in {(c, s) for c in CELLS for s in SEEDS} or m["status"] != "COMPLETED":
                raise RuntimeError(f"Unapproved/failed/incomplete run: {path}")
            run_dir = path.parent
            recorded = read_json(run_dir / "checksums.json")
            for relative, expected in recorded.items():
                if sha(run_dir / relative) != expected:
                    raise RuntimeError(f"Artifact checksum mismatch: {run_dir / relative}")
            session_root = path.parents[2]
            candidate_contract = read_json(session_root / "contract.json")
            if digest(candidate_contract) != m["contract_sha256"]:
                raise RuntimeError("Manifest/contract mismatch")
            if contract is None:
                contract = candidate_contract
                subset = np.load(session_root / "test_has_emoji.npy", allow_pickle=False)
                for relative, expected_hash in contract["source_files"].items():
                    if sha(Path(__file__).resolve().parent / relative) != expected_hash:
                        raise RuntimeError(f"Finalizer source/resource differs from training: {relative}")
                analysis_versions = packages()
                if str(np.__version__) != analysis_versions.get("numpy"):
                    raise RuntimeError("Loaded NumPy differs from installed version; restart Python")
                for key in ("numpy", "scipy", "scikit-learn", "pandas", "emoji"):
                    if analysis_versions.get(key) != contract["packages"].get(key):
                        raise RuntimeError(f"CPU analysis numerical dependency differs: {key}")
            if canonical(candidate_contract) != canonical(contract):
                raise RuntimeError("Cross-session environment/source/data contract mismatch")
            if array_hash(np.load(session_root / "test_has_emoji.npy", allow_pickle=False)) != contract["subset"]["membership_sha256"]:
                raise RuntimeError("Frozen subset membership changed")
            runs[key] = run_dir
    expected = {(c, s) for c in CELLS for s in SEEDS}
    if set(runs) != expected:
        raise RuntimeError(f"All nine runs required; missing {sorted(expected - set(runs))}")
    test_ids = val_ids = test_y = val_y = None
    records, arrays = [], {}
    for (cell, seed), run_dir in runs.items():
        loaded = {name: np.load(run_dir / f"{name}.npy", allow_pickle=False)
                  for name in ("test_ids", "val_ids", "test_targets", "val_targets", "test_probs", "val_probs", "thresholds")}
        if test_ids is None:
            test_ids, val_ids = loaded["test_ids"], loaded["val_ids"]
            test_y, val_y = loaded["test_targets"], loaded["val_targets"]
        for name, reference in (("test_ids", test_ids), ("val_ids", val_ids), ("test_targets", test_y), ("val_targets", val_y)):
            if not np.array_equal(loaded[name], reference):
                raise RuntimeError(f"Cross-run row/target alignment failure: {cell}/{seed}/{name}")
        for split in ("val", "test"):
            if digest(loaded[f"{split}_ids"].tolist()) != contract["data"][split]["ordered_ids_sha256"]:
                raise RuntimeError("Ordered IDs differ from frozen preflight")
            if array_hash(loaded[f"{split}_targets"]) != contract["data"][split]["targets_sha256"]:
                raise RuntimeError("Targets differ from frozen preflight")
            validate_arrays(loaded[f"{split}_probs"], loaded[f"{split}_targets"])
        arrays[(cell, seed)] = loaded
        records.append({"configuration": cell, "seed": seed, **metrics(loaded["test_probs"], test_y, loaded["thresholds"])})
    per_seed = pd.DataFrame(records).sort_values(["configuration", "seed"])
    per_seed.to_csv(root / "per_seed_test_metrics.csv", index=False)
    summary = []
    metric_names = ("MF1-opt", "MF1-0.5", "Micro-F1", "mAP")
    ensemble, subset_rows = {}, []
    np.save(root / "test_ids.npy", test_ids, allow_pickle=False)
    np.save(root / "test_targets.npy", test_y, allow_pickle=False)
    np.save(root / "test_has_emoji.npy", subset, allow_pickle=False)
    for cell in CELLS:
        group = per_seed[per_seed.configuration == cell]
        summary.append({"configuration": cell, "n_seeds": 3, **{f"{k}_{stat}": float(group[k].mean() if stat == "mean" else group[k].std(ddof=1))
                                                              for k in metric_names for stat in ("mean", "std")}})
        vp = np.mean(np.stack([arrays[(cell, s)]["val_probs"] for s in SEEDS]), axis=0)
        tp = np.mean(np.stack([arrays[(cell, s)]["test_probs"] for s in SEEDS]), axis=0)
        thresholds = legacy.optimize_per_class_thresholds(vp, val_y)
        ensemble[cell] = (tp, thresholds)
        for name, arr in (("val_probs", vp), ("test_probs", tp), ("thresholds", thresholds)):
            np.save(root / f"{cell}_ensemble_{name}.npy", arr, allow_pickle=False)
        for scope, membership in (("emoji", subset), ("nonemoji", ~subset)):
            subset_rows.append({"configuration": cell, "seed_status": "three_seed_probability_ensemble", "subset": scope,
                                "n": int(membership.sum()), **metrics(tp[membership], test_y[membership], thresholds)})
            for seed in SEEDS:
                run = arrays[(cell, seed)]
                subset_rows.append({"configuration": cell, "seed_status": f"seed_{seed}", "subset": scope,
                                    "n": int(membership.sum()), **metrics(run["test_probs"][membership], test_y[membership], run["thresholds"])})
    pd.DataFrame(summary).to_csv(root / "mean_std_test_metrics.csv", index=False)
    pd.DataFrame([{"configuration": cell, **metrics(p, test_y, t)} for cell, (p, t) in ensemble.items()]).to_csv(root / "ensemble_test_metrics.csv", index=False)
    pd.DataFrame(subset_rows).to_csv(root / "subset_test_metrics.csv", index=False)
    support_rows = []
    for scope, membership in (("full", np.ones(len(test_y), dtype=bool)), ("emoji", subset), ("nonemoji", ~subset)):
        for k, label in enumerate(contract["labels"]):
            support_rows.append({"subset": scope, "label_id": k, "label": label, "positive_support": int(test_y[membership, k].sum()), "n": int(membership.sum())})
    pd.DataFrame(support_rows).to_csv(root / "label_supports.csv", index=False)
    tests = []
    specs = [("full", "B-C1", np.ones(len(test_y), dtype=bool)), ("full", "B-A3", np.ones(len(test_y), dtype=bool)),
             ("emoji", "B-C1", subset), ("nonemoji", "B-C1", ~subset)]
    baseline = ensemble["B-C0"][0] >= ensemble["B-C0"][1]
    for scope, cell, membership in specs:
        treatment = ensemble[cell][0] >= ensemble[cell][1]
        result, draws = paired_bootstrap(test_y[membership], baseline[membership], treatment[membership],
                                         SETTINGS["bootstrap_iterations"], SETTINGS["bootstrap_seed"])
        name = f"{scope}_{cell}_minus_B-C0"
        result.update(comparison=name, n=int(membership.sum()))
        tests.append(result)
        np.save(root / f"bootstrap_{name}.npy", draws, allow_pickle=False)
    adjusted = holm([x["p_two_sided_centered_bootstrap"] for x in tests])
    if [row["comparison"] for row in tests] != SETTINGS["holm_family"]:
        raise RuntimeError("The comparison family differs from the predeclared contract")
    for row, p in zip(tests, adjusted):
        row["holm_p_four_comparison_family"] = float(p)
        row["reject_at_0.05_after_holm"] = bool(p <= 0.05)
    pd.DataFrame(tests).to_csv(root / "paired_bootstrap_holm.csv", index=False)
    write_json(root / "analysis_provenance.json", {"contract_sha256": digest(contract), "contract": contract,
               "artifact_roots": [str(p) for p in artifact_roots], "runs": {f"{c}/{s}": str(p) for (c, s), p in runs.items()},
               "scope": "new matched execution; three seeds per cell; disclose actual multi-session execution",
               "bootstrap_scope": "three-seed probability ensembles; comment uncertainty conditional on these fitted models, not seed uncertainty",
               "absent_labels": SETTINGS["macro_label_policy"], "analysis_packages": packages(), "at": now()})
    write_json(root / "checksums.json", checksum_tree(root))
    print("CPU analysis complete:", root)
    print(per_seed.to_string(index=False))
    print(pd.DataFrame(tests).to_string(index=False))
    return str(root)


def package_small(root):
    """ZIP small audit/prediction files; retain checkpoints separately without duplication."""
    import zipfile
    root = Path(root)
    write_json(root / "checksums.json", checksum_tree(root))
    archive = root.parent / (root.name + "_reports_and_arrays.zip")
    excluded = []
    with zipfile.ZipFile(archive, mode="x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix == ".pt":
                excluded.append(str(path.relative_to(root)))
            else:
                z.write(path, arcname=str(Path(root.name) / path.relative_to(root)))
        z.writestr(root.name + "/CHECKPOINTS_RETAINED_SEPARATELY.json", canonical(excluded))
    print("Small report/array archive:", archive)
    print("Keep the full saved Kaggle output too; it contains the", len(excluded), "immutable checkpoint files.")
    return str(archive)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "train-one":
        run_one(read_json(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        raise SystemExit("Only the approved train-one entry point is exposed; use the notebook for preflight/finalization.")
