"""Matched single-device R3 training, using the controlled R1 text and emoji paths."""
import csv
import hashlib
import io
import json
import logging
import math
import os
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from scripts import run_decisive_ablations as r1
from src.c3_clean.losses import AsymmetricLoss, effective_number_class_weights


REFERENCE_HASH = "935e845bd2c586e39e16da89839eab6744e84009f983a67b24c112cd3b0a15e7"
MODEL_REVISION = "196a62afad9cbe4f52a54aabad828b13f0eec59a"
SPLITS = ("train", "val", "test")
SOURCE_FILES = ("src/r3_training.py", "scripts/r3_train.py", "src/c3_clean/losses.py",
                "scripts/run_decisive_ablations.py", "scripts/r3_kaggle_entry.py")


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def id_digest(ids):
    return digest(ids)


def lf_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def protocol_digest(record, config):
    model = {k: v for k, v in config["model"].items() if k not in ("use_emoji_branch", "projection_order")}
    return digest(dict(contract=record["contract_sha256"], runtime=record["runtime"], device=record["device"],
                       source_commit=record["source_commit"], source_files=record["source_files_sha256"],
                       data=record["data"], model=model,
                       **{k: config[k] for k in ("training", "preprocessing", "loss", "thresholds")}))


def file_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for buf in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(buf)
        return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_recipe(config, seed, run_id):
    cell = config["experiment_id"]
    require(cell in ("F7", "F8") and type(seed) is int and seed in (42, 1, 7), "Unsupported configuration or seed")
    require(re.fullmatch(rf"R3-{cell}-S{seed}-A[0-9]{{2,}}", run_id), "Run ID does not match cell/seed")
    expected = {
        "model": dict(model_name="uitnlp/visobert", revision=MODEL_REVISION, num_labels=28,
                      max_length=160, use_fast_tokenizer=False, pooling="masked_mean", dropout=0.2,
                      use_emoji_branch=cell == "F8", emoji_dim=300,
                      projection_order="linear_gelu_layernorm" if cell == "F8" else "none"),
        "preprocessing": dict(apply_clean_text=True, replace_emoji_with_text=True, apply_pyvi=False,
                              emoji_extraction="char_emoji_data", oov_policy="include_zero_in_mean_no_gate",
                              emoji_package_version="2.15.0"),
        "loss": dict(type="asl_cb", gamma_negative=4.0, gamma_positive=0.0, probability_clip=0.05,
                     eps=1e-8, use_cb_reweighting=True, effective_number_beta=0.999,
                     cb_normalization="unit_mean_positive_term"),
        "training": dict(seeds=[42, 1, 7], batch_size=32, eval_batch_size=64, learning_rate=5e-5,
                         weight_decay=0.01, epochs=12, warmup_epochs=1, early_stopping_patience=3,
                         gradient_clip_norm=1, precision="fp32", checkpoint_selection_metric="val_macro_f1_fixed_0_5",
                         num_workers=2, gradient_accumulation_steps=1, devices_per_process=1),
        "thresholds": dict(source_split="validation", grid_start=0.05, grid_stop_exclusive=0.95,
                           grid_step=0.01, clip_min=0.15, clip_max=0.85, min_validation_positives=10,
                           low_support_default=0.5),
    }
    require(set(config) == {"experiment_id", "description", "lineage", *expected}
            and config["lineage"] == "r3_matched_section_6_4", "Unexpected recipe fields or lineage")
    for section, values in expected.items():
        require(set(config[section]) == set(values), f"Unexpected fields in {section}")
        for key, value in values.items():
            actual = config[section][key]
            require(actual == value and (type(actual) is bool) == (type(value) is bool), f"Protocol mismatch: {section}.{key}")
    return cell


def make_objective(train_targets, loss):
    require(loss["type"] == "asl_cb" and loss["use_cb_reweighting"] is True, "Expected ASL with CB enabled")
    weights = effective_number_class_weights(train_targets, beta=loss["effective_number_beta"])
    return AsymmetricLoss(gamma_negative=loss["gamma_negative"], gamma_positive=loss["gamma_positive"],
                          probability_clip=loss["probability_clip"], eps=loss["eps"],
                          positive_class_weights=torch.from_numpy(weights))


class SamplesWithIds(r1.AblationDataset):
    def __init__(self, frame, tokenizer, **kwargs):
        super().__init__(frame, tokenizer, **kwargs)
        self.ids = frame["id"].astype(str).tolist()

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["sample_id"] = self.ids[index]
        return item


def forward_batch(model, batch, device):
    inputs = {name: batch[name].to(device, non_blocking=True)
              for name in ("input_ids", "attention_mask", "emoji_vectors") if name in batch}
    logits, _ = model(**inputs)
    return logits


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, targets, probs = [], [], []
    for batch in loader:
        ids.extend(batch["sample_id"])
        targets.append(batch["labels"].numpy())
        logits = forward_batch(model, batch, device)
        require(torch.isfinite(logits).all().item(), "Nonfinite prediction logits")
        probs.append(logits.sigmoid().cpu().numpy())
    return ids, np.concatenate(targets), np.concatenate(probs)


def check_predictions(prediction, expected):
    ids, targets, probs = prediction
    reference_ids, reference_targets = expected
    require(ids == reference_ids and len(ids) == len(set(ids)), "Prediction IDs missing, duplicated or out of order")
    require(np.array_equal(targets, reference_targets), "Prediction targets do not match canonical targets")
    require(targets.shape == probs.shape and probs.shape == (len(ids), 28) and probs.dtype == np.float32,
            "Invalid prediction shape or dtype")
    require(np.isfinite(probs).all() and np.all((0 <= probs) & (probs <= 1)), "Invalid probabilities")


def fit_export(model, loaders, expected, criterion, settings, seed, cell, out, device, logger):
    """Train once, restore the strict first-best validation checkpoint, and export both splits."""
    from transformers import get_linear_schedule_with_warmup

    model = model.float().to(device)
    criterion = criterion.to(device)
    placement = {str(t.device) for t in (*model.parameters(), *model.buffers(), *criterion.buffers())}
    require(placement == {str(device)}, f"Expected all tensors on {device}, got {placement}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
                                  betas=(0.9, 0.999), eps=1e-8)
    batches = len(loaders["train"])
    require(batches > 0, "Empty training loader")
    warmup_steps, total_steps = max(1, round(batches * settings["warmup_epochs"])), batches * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    checkpoint = out / "best_checkpoint.pt"
    if checkpoint.exists() or (out / "metrics.json").exists():
        raise FileExistsError("Output already contains training artifacts")
    best_score, best_epoch = -1.0, 0
    logger.info("device=%s optimizer=AdamW lr=%g weight_decay=%g warmup_steps=%d total_steps=%d",
                device, settings["learning_rate"], settings["weight_decay"], warmup_steps, total_steps)
    with (out / "training_history.csv").open("x", newline="", encoding="utf-8") as history:
        writer = csv.writer(history)
        writer.writerow(["epoch", "mean_batch_loss", "val_mf1_fixed_0_5", "best_epoch", "decision"])
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            total = 0.
            for batch in loaders["train"]:
                logits = forward_batch(model, batch, device)
                loss = criterion(logits, batch["labels"].to(device, non_blocking=True))
                require((torch.isfinite(logits).all() & torch.isfinite(loss)).item(), "Nonfinite training logits or loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                total += loss.item()
            preds = predict(model, loaders["val"], device)
            check_predictions(preds, expected["val"])
            score = r1.compute_macro_f1_fixed(preds[2], preds[1], threshold=0.5)
            improved = score > best_score
            if improved:
                best_score, best_epoch = score, epoch
                torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch, val_macro_f1=score,
                                seed=seed, experiment=cell), checkpoint)
            stop = epoch - best_epoch >= settings["early_stopping_patience"]
            decision = ("early_stop" if stop else "max_epochs" if epoch == settings["epochs"]
                        else "best" if improved else "continue")
            writer.writerow([epoch, total/batches, score, best_epoch, decision])
            history.flush()
            logger.info("epoch=%d loss=%.8f val_mf1_0.5=%.8f best_epoch=%d decision=%s",
                        epoch, total/batches, score, best_epoch, decision)
            if stop:
                break
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    require((state["epoch"], state["seed"], state["experiment"], state["val_macro_f1"]) ==
            (best_epoch, seed, cell, best_score), "Winning checkpoint mismatch")
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    logger.info("reloaded_best_epoch=%d val_mf1_0.5=%.8f", best_epoch, best_score)
    metrics = dict(experiment=cell, seed=seed, best_epoch=best_epoch, best_val_mf1_fixed_0_5=best_score,
                   epochs_completed=epoch, stop_reason=decision, checkpoint_reloaded=True,
                   actual_tensor_devices=sorted(placement), warmup_steps=warmup_steps, total_scheduler_steps=total_steps)
    for split in ("val", "test"):
        prediction = predict(model, loaders[split], device)
        check_predictions(prediction, expected[split])
        ids, targets, probs = prediction
        if split == "val":
            thresholds = r1.optimize_per_class_thresholds(probs, targets)
            require(thresholds.shape == (28,) and np.isfinite(thresholds).all()
                    and np.all((0.15 <= thresholds) & (thresholds <= 0.85)), "Invalid validation thresholds")
            np.save(out / "thresholds.npy", thresholds, allow_pickle=False)
        np.save(out / f"{split}_sample_ids.npy", np.asarray(ids, dtype=str), allow_pickle=False)
        np.save(out / f"probs_{split}.npy", probs.astype(np.float32), allow_pickle=False)
        np.save(out / f"targets_{split}.npy", targets.astype(np.uint8), allow_pickle=False)
        metrics[split] = dict(mf1_opt=r1.compute_macro_f1_at_thresholds(probs, targets, thresholds),
                              mf1_fix=r1.compute_macro_f1_fixed(probs, targets),
                              micro_f1=r1.compute_micro_f1_at_thresholds(probs, targets, thresholds),
                              map=r1.compute_map(probs, targets))
    require(math.isclose(metrics["val"]["mf1_fix"], best_score, rel_tol=0, abs_tol=1e-12),
            "Reloaded checkpoint did not reproduce the winning validation score")
    write_json(out / "metrics.json", metrics)
    return metrics

def runtime_info(reference):
    packages = {}
    for name in reference["packages"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), packages=packages,
                cuda=torch.version.cuda, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])


def checked_inputs(args, contract, *, require_raw_lf=False):
    model_files = {p.relative_to(args.model_dir).as_posix() for p in args.model_dir.rglob("*")
                   if p.is_file() and ".cache" not in p.parts}
    require(model_files == set(contract["model_files"]), "Unexpected model snapshot contents")
    for name, sha in contract["model_files"].items():
        require(file_hash(args.model_dir / name) == sha, f"Model file mismatch: {name}")
    require(file_hash(args.emoji2vec_path) == contract["bundle_files"]["emoji2vec.bin"], "Emoji2Vec hash mismatch")
    return checked_corpus(args.data_dir, args.docs_dir, contract, require_raw_lf=require_raw_lf)


def checked_corpus(data_dir, docs_dir, contract, *, require_raw_lf=False):
    for name, sha in contract["bundle_files"].items():
        if name.startswith("docs/"):
            require(file_hash(docs_dir / Path(name).name) == sha, f"Preprocessing resource mismatch: {name}")
    r1_hash = lf_hash(Path(r1.__file__))
    require(r1_hash == contract["bundle_files"]["run_decisive_ablations.py"], "R1 backbone code changed")
    label_dict = json.loads((docs_dir / "label_dict.json").read_text(encoding="utf-8"))
    require(label_dict == contract["label_order"], "Label order mismatch")
    labels = [label_dict[str(i)] for i in range(28)]
    require(labels == list(r1.EMOTION_LABELS), "Label names differ from R1")
    patterns, emojis, teens = r1.load_preprocessing_resources(docs_dir)
    clean = r1.build_clean_text_fn(patterns, teens, emojis, replace_emoji_with_text=True)
    frames, expected, observed = {}, {}, {}
    seen_ids = set()
    for split in SPLITS:
        ref = contract["data"][split]
        path = data_dir / (split + ".csv")
        raw_hash, normalized_hash = file_hash(path), lf_hash(path)
        require(normalized_hash == ref["csv_sha256"] and (not require_raw_lf or raw_hash == normalized_hash),
                f"CSV mismatch: {split}")
        # The Windows checkout can include CRLF within quoted text. Parse the
        # same LF representation that the reference hashed and tokenized.
        source = path if raw_hash == normalized_hash else io.BytesIO(path.read_bytes().replace(b"\r\n", b"\n"))
        frame = r1.load_split_csv(source, clean)
        ids = frame["id"].astype(str).tolist()
        targets = np.stack(frame["multi_hot"].tolist()).astype(np.uint8)
        require(id_digest(ids) == ref["ids_sha256"] and len(ids) == len(set(ids)) == ref["rows"],
                f"IDs differ: {split}")
        require(seen_ids.isdisjoint(ids), "Cross-split ID overlap")
        seen_ids.update(ids)
        target_digest = hashlib.sha256(targets.tobytes()).hexdigest()
        require(target_digest == ref["targets_sha256"], f"Targets differ: {split}")
        observed[split] = dict(csv_sha256_lf=normalized_hash, ids_sha256=id_digest(ids),
                               targets_sha256=target_digest, rows=len(ids))
        frames[split], expected[split] = frame, (ids, targets)
    return labels, frames, expected, observed


def construct_attempt(args, config, frames, expected, device):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), use_fast=False, local_files_only=True)
    require(not tokenizer.is_fast, "Expected slow tokenizer")
    enabled = config["model"]["use_emoji_branch"]
    e2v = None
    if enabled:
        from gensim.models import KeyedVectors
        e2v = KeyedVectors.load_word2vec_format(str(args.emoji2vec_path), binary=True)
        require(e2v.vector_size == 300 and len(e2v) == 1661 and np.isfinite(e2v.vectors).all(), "Invalid Emoji2Vec")
    r1.set_seed(args.seed)
    settings = config["training"]
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {}
    for split in SPLITS:
        dataset = SamplesWithIds(frames[split], tokenizer, max_length=config["model"]["max_length"],
                                 e2v=e2v, use_emoji_vectors=enabled)
        train = split == "train"
        loaders[split] = DataLoader(dataset, batch_size=settings["batch_size" if train else "eval_batch_size"],
                    shuffle=train, num_workers=settings["num_workers"], pin_memory=device.type == "cuda",
                    generator=generator if train else None)
    model_type = r1.EmojiBranchModel if enabled else r1.BaselineModel
    model = model_type(str(args.model_dir), num_labels=28, dropout=config["model"]["dropout"])
    objective = make_objective(expected["train"][1], config["loss"])
    return tokenizer, loaders, model, objective


def run_attempt(args):
    from datetime import datetime, timezone
    from scripts.r3_kaggle_entry import read_json, validate_receipt

    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    cell = validate_recipe(config, args.seed, args.run_id)
    require(re.fullmatch(r"[0-9a-f]{40}", args.source_commit), "Expected source Git commit SHA")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f"r3.training.{args.run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = (logging.FileHandler(out / "train.log", encoding="utf-8"), logging.StreamHandler(sys.stdout))
    for handler in handlers:
        logger.addHandler(handler)
    record = dict(status="RUNNING", run_id=args.run_id, seed=args.seed, config=cell, argv=sys.argv,
                  source_commit=args.source_commit, model_revision=MODEL_REVISION,
                  started_utc=datetime.now(timezone.utc).isoformat(), device=args.device)
    try:
        write_json(out / "metadata.json", record)
        write_json(out / "config.json", config)
        record["config_sha256"] = file_hash(out / "config.json")
        contract = json.loads(args.reference_contract.read_text(encoding="utf-8-sig"))
        require(digest(contract) == REFERENCE_HASH and contract["model_revision"] == MODEL_REVISION, "Wrong R1 contract")
        runtime = runtime_info(contract["runtime"])
        record.update(contract_sha256=REFERENCE_HASH, runtime=runtime, visible_gpu_count=len(runtime["gpus"]))
        device = torch.device(args.device)
        receipt = None
        if device.type == "cuda":
            require(runtime == contract["runtime"], "Runtime differs from the frozen R1 hardware/software contract")
            require(args.preflight_receipt is not None, "CUDA training requires a matched preflight receipt")
            receipt = read_json(args.preflight_receipt)
            validate_receipt(receipt, dict(cell=cell, seed=args.seed, run_id=args.run_id, base_commit=args.source_commit,
                                           config_sha256=lf_hash(args.config),
                                           expected_dataset_version=args.verified_dataset_version), args.payload_sha256, contract)
            torch.cuda.set_device(device)
        labels, frames, expected, data = checked_inputs(args, contract, require_raw_lf=device.type == "cuda")
        write_json(out / "labels.json", labels)
        root = Path(__file__).resolve().parents[1]
        src = {name: lf_hash(root / name) for name in SOURCE_FILES}
        record.update(source_files_sha256=src, data=data, input_config_sha256=lf_hash(args.config),
                      model_files_sha256=contract["model_files"], emoji2vec_sha256=contract["bundle_files"]["emoji2vec.bin"])
        if receipt is not None:
            require(all(receipt["files"][name] == sha for name, sha in src.items()), "Preflight source files differ")
            write_json(out / "preflight_receipt.json", receipt)
            record.update(payload_sha256=args.payload_sha256, preflight_sha256=file_hash(out / "preflight_receipt.json"),
                          operator_verified_dataset_version=args.verified_dataset_version,
                          active_cuda_index=torch.cuda.current_device(), active_gpu=torch.cuda.get_device_name(device))
        record["protocol_sha256"] = protocol_digest(record, config)
        settings = config["training"]
        tokenizer, loaders, model, objective = construct_attempt(args, config, frames, expected, device)
        record.update(architecture=type(model).__name__, tokenizer=type(tokenizer).__name__, tokenizer_is_fast=tokenizer.is_fast,
                      objective="ASL+CB", optimizer="AdamW", precision="fp32",
                      backend_flags=dict(cudnn_deterministic=torch.backends.cudnn.deterministic,
                                         cudnn_benchmark=torch.backends.cudnn.benchmark,
                                         float32_matmul_precision=torch.get_float32_matmul_precision()),
                      cb_positive_weights=objective.positive_class_weights.tolist(),
                      train_positive_counts=expected["train"][1].sum(axis=0).tolist(),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        write_json(out / "metadata.json", record)
        metrics = fit_export(model, loaders, expected, objective, settings, args.seed, cell, out, device, logger)
        record.update(checkpoint_sha256=file_hash(out / "best_checkpoint.pt"), best_epoch=metrics["best_epoch"],
                      actual_tensor_devices=metrics["actual_tensor_devices"],
                      finished_utc=datetime.now(timezone.utc).isoformat(),
                      status="COMPLETE" if device.type == "cuda" else "CPU_DIAGNOSTIC")
        write_json(out / "metadata.json", record)
        logger.info("exported run=%s status=%s", args.run_id, record["status"])
        for handler in handlers:
            handler.flush()
        write_json(out / "checksums.json", {p.name: file_hash(p) for p in sorted(out.iterdir()) if p.is_file()})
    except BaseException as err:
        record.update(status="FAILED", error=f"{type(err).__name__}: {err}", finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "metadata.json", record)
        logger.exception("attempt failed")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
