"""Validate a staged row, then preflight or execute that row on Kaggle."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

DATASET = "nhatphatnguyen/vigoemotions"
SPLITS = ("train", "val", "test")
REFERENCE = "935e845bd2c586e39e16da89839eab6744e84009f983a67b24c112cd3b0a15e7"
CODE = ("scripts/r3_train.py", "src/r3_training.py", "src/__init__.py", "src/c3_clean/__init__.py",
        "src/c3_clean/losses.py", "scripts/run_decisive_ablations.py", "scripts/r3_kaggle_entry.py")
RESOURCES = ("docs/label_dict.json", "docs/patterns.json", "docs/emojis.json", "docs/teencode4.txt")


def sha(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def data_provenance(ref):
    return {s: dict(csv_sha256_lf=r["csv_sha256"], ids_sha256=r["ids_sha256"],
                    targets_sha256=r["targets_sha256"], rows=r["rows"]) for s, r in ref["data"].items()}


def lf_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def validate_row(row, ref, root):
    require(digest(ref) == REFERENCE, "Unexpected R1 reference contract")
    cell, seed = row["cell"], row["seed"]
    require(cell in ("F7", "F8") and type(seed) is int and seed in (42, 1, 7), "Unexpected cell or seed")
    require(re.fullmatch(rf"R3-{cell}-S{seed}-A[0-9]{{2,}}", row["run_id"]), "Invalid row run ID")
    require(re.fullmatch("[a-f0-9]{40}", row["base_commit"]), "Invalid base commit")
    require(row["dataset"] == DATASET and type(row["expected_dataset_version"]) is int
            and row["expected_dataset_version"] > 0, "Unexpected dataset or proposed version")
    config = f"configs/canonical/{cell.lower()}_r3_matched.yaml"
    require(row["config"] == config, "Wrong row configuration")
    expected = {*CODE, *RESOURCES, config, "reference.json"}
    require(set(row["files"]) == expected and row["config_sha256"] == row["files"][config], "Invalid package file manifest")
    for name in sorted(expected):
        require(sha(root / name) == row["files"][name], f"Bundle mismatch: {name}")
    aliases = {"scripts/run_decisive_ablations.py": "run_decisive_ablations.py"}
    for name in (*RESOURCES, "scripts/run_decisive_ablations.py"):
        require(row["files"][name] == ref["bundle_files"][aliases.get(name, name)], f"R1 source mismatch: {name}")


def validate_receipt(receipt, row, fingerprint, ref):
    require(isinstance(fingerprint, str) and re.fullmatch("[a-f0-9]{64}", fingerprint)
            and receipt.get("payload_sha256") == fingerprint
            and receipt.get("status") == "PREFLIGHT_PASS" and receipt.get("mode") == "preflight"
            and receipt.get("training_started") is False,
            "Preflight did not pass for this payload")
    for key in ("cell", "seed", "run_id", "base_commit", "config_sha256", "files", "expected_dataset_version"):
        if key in row:
            require(receipt.get(key) == row[key] and type(receipt[key]) is type(row[key]),
                    f"Preflight {key} differs from this row")
    require(receipt.get("contract_sha256") == digest(ref)
            and receipt.get("dataset") == DATASET
            and receipt.get("data") == data_provenance(ref)
            and receipt.get("model_revision") == ref["model_revision"]
            and receipt.get("model_files_sha256") == ref["model_files"]
            and receipt.get("emoji2vec_sha256") == ref["bundle_files"]["emoji2vec.bin"]
            and receipt.get("runtime") == ref["runtime"], "Preflight contract, inputs or runtime mismatch")
    require(receipt.get("active_cuda_index") == 0 and receipt.get("active_gpu") == ref["runtime"]["gpus"][0]
            and receipt.get("visible_gpu_count") == len(ref["runtime"]["gpus"])
            and receipt.get("actual_tensor_devices") == ["cuda:0"]
            and receipt.get("forward_shape") == [32, 28] and receipt.get("tokenizer_is_fast") is False,
            "Preflight did not verify the one-device forward")
    require(type(receipt.get("expected_dataset_version")) is int and receipt["expected_dataset_version"] > 0,
            "Preflight missing proposed dataset version")
    mounted = receipt.get("mounted_csv_sha256", {})
    require(set(mounted) == set(SPLITS) and all(re.fullmatch("[a-f0-9]{64}", value) for value in mounted.values()),
            "Preflight missing raw mounted CSV hashes")


def find_data(root, ref):
    candidates = []
    for mount in (root / "datasets" / DATASET, root / DATASET, root / DATASET.split("/")[-1]):
        if mount.is_dir():
            for train in mount.rglob("train.csv"):
                base = train.parent
                if all((base / f"{s}.csv").is_file()
                       and hashlib.sha256(lf_bytes(base / f"{s}.csv")).hexdigest() == ref["data"][s]["csv_sha256"]
                       for s in SPLITS):
                    candidates.append(base)
    require(len(set(candidates)) == 1, "Expected one LF-equivalent corpus in the ViGoEmotions dataset mount")
    return candidates[0]


def prepare_corpus(mount, destination, ref):
    """Keep the mounted source intact and give the trainer byte-exact R1 LF files."""
    destination.mkdir(exist_ok=False)
    raw_hashes = {}
    for split in SPLITS:
        name = f"{split}.csv"
        raw = (mount / name).read_bytes()
        canonical = raw.replace(b"\r\n", b"\n")
        require(hashlib.sha256(canonical).hexdigest() == ref["data"][split]["csv_sha256"],
                f"Mounted split differs from R1 after LF normalization: {split}")
        raw_hashes[split] = hashlib.sha256(raw).hexdigest()
        (destination / name).write_bytes(canonical)
    return raw_hashes


def mounted_emoji2vec(corpus, ref):
    # ViGoEmotions v3 places the fixed vector file beside its corpus directory.
    root = corpus.parent if corpus.name == "corpus" else corpus
    path = root / "emoji2vec.bin"
    require(path.is_file() and sha(path) == ref["bundle_files"]["emoji2vec.bin"],
            "Mounted Emoji2Vec differs from the frozen R1 asset")
    return path


def install_runtime(expected, status, manifest):
    pins = expected["packages"]
    installed = {}
    for package in pins:
        try:
            installed[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed[package] = None
    status["observed_before_install"] = dict(python=platform.python_version(), packages=installed)
    write_json(manifest, status)
    require(platform.python_version() == expected["python"] and installed["torch"] == pins["torch"],
            "Kaggle Python or torch differs from the R1 reference")
    changed = [f"{name}=={version}" for name, version in pins.items() if installed[name] != version]
    # Freeze all R1 pins together so pip cannot float a dependency that was already correct.
    if changed:
        subprocess.run([sys.executable, "-m", "pip", "install", *[f"{n}=={v}" for n, v in pins.items() if n != "torch"]],
                       check=True)


def remote(args, row, ref, receipt):
    from types import SimpleNamespace
    output = Path("/kaggle/working") / (row["run_id"] + "-" + args.mode)
    output.mkdir(exist_ok=False)
    manifest = output / "preflight.json"
    status = {**row, "status": "PREFLIGHT_RUNNING", "mode": args.mode, "payload_sha256": args.payload_sha256,
              "contract_sha256": digest(ref), "mounted_dataset_version": None}
    try:
        write_json(manifest, status)
        if args.mode == "train":
            # Keep the operator-verified catalog/version evidence distinct from byte checks.
            status["operator_verified_dataset_version"] = args.verified_dataset_version
        install_runtime(ref["runtime"], status, manifest)
        import numpy as np
        import torch
        import yaml
        from huggingface_hub import snapshot_download
        from src.r3_training import (checked_inputs, construct_attempt, forward_batch, runtime_info, validate_recipe)
        runtime = runtime_info(ref["runtime"])
        status.update(runtime=runtime, visible_gpu_count=len(runtime["gpus"]))
        write_json(manifest, status)
        require(runtime == ref["runtime"], "Visible allocation or software stack differs from the R1 reference")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        config = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
        validate_recipe(config, row["seed"], row["run_id"])
        mount = find_data(Path("/kaggle/input"), ref)
        dataset = Path("canonical_corpus").resolve()
        raw_hashes = prepare_corpus(mount, dataset, ref)
        e2v = mounted_emoji2vec(mount, ref)
        status.update(data_mount=str(mount), mounted_csv_sha256=raw_hashes, emoji2vec_sha256=sha(e2v))
        write_json(manifest, status)
        snapshot = Path(snapshot_download("uitnlp/visobert", revision=ref["model_revision"],
                                          local_dir="model_snapshot", allow_patterns=list(ref["model_files"])))
        inputs = SimpleNamespace(data_dir=dataset, model_dir=snapshot, docs_dir=Path("docs"),
                                 emoji2vec_path=e2v, seed=row["seed"])
        _, frames, expected, data = checked_inputs(inputs, ref, require_raw_lf=True)
        status.update(data_dir=str(dataset), data=data, model_revision=ref["model_revision"],
                      model_files_sha256=ref["model_files"], active_cuda_index=torch.cuda.current_device(),
                      active_gpu=torch.cuda.get_device_name(device))
        with (output / "pip_freeze.txt").open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
        if args.mode == "preflight":
            tokenizer, _, model, objective = construct_attempt(inputs, config, frames, expected, device)
            model.float().to(device).eval()
            objective.to(device)
            tokens = tokenizer(["synthetic preflight input"] * 32, padding="max_length", truncation=True,
                               max_length=160, return_tensors="pt")
            if row["cell"] == "F8":
                tokens["emoji_vectors"] = torch.zeros(32, 300, dtype=torch.float32)
            with torch.no_grad():
                logits = forward_batch(model, tokens, device)
            require(list(logits.shape) == [32, 28] and torch.isfinite(logits).all().item()
                    and np.isfinite(objective.positive_class_weights.cpu().numpy()).all(), "Invalid synthetic forward or objective")
            devices = sorted({str(t.device) for t in (*model.parameters(), *model.buffers(), *objective.buffers(), logits)})
            status.update(status="PREFLIGHT_PASS", actual_tensor_devices=devices, forward_shape=list(logits.shape),
                          tokenizer_is_fast=tokenizer.is_fast, training_started=False)
            validate_receipt(status, row, args.payload_sha256, ref)
        else:
            for key in ("data", "mounted_csv_sha256", "emoji2vec_sha256", "model_files_sha256",
                        "runtime", "active_cuda_index", "active_gpu"):
                require(status[key] == receipt[key], f"Train-time {key} differs from preflight")
            status.update(status="TRAIN_INPUTS_VERIFIED", training_started=True)
            write_json(manifest, status)
            command = [sys.executable, "scripts/r3_train.py", "--config", row["config"], "--seed", str(row["seed"]),
                       "--run-id", row["run_id"], "--data-dir", str(dataset), "--docs-dir", "docs", "--emoji2vec-path",
                       str(e2v), "--model-dir", str(snapshot), "--reference-contract", "reference.json",
                       "--output-dir", str(output / "bundle"), "--source-commit", row["base_commit"],
                       "--preflight-receipt", str(args.preflight_receipt), "--payload-sha256", args.payload_sha256,
                       "--verified-dataset-version", str(args.verified_dataset_version)]
            print("Executing", command, flush=True)
            run = subprocess.run(command, check=False)
            status["train_exit_code"] = run.returncode
            require(run.returncode == 0 and read_json(output / "bundle/metadata.json")["status"] == "COMPLETE",
                    "Training did not produce a complete bundle")
            status["status"] = "TRAIN_COMPLETE"
        write_json(manifest, status)
        print(status["status"], row["run_id"], args.payload_sha256, flush=True)
    except BaseException as error:
        status.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        write_json(manifest, status)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "train"))
    parser.add_argument("payload_sha256")
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--verified-dataset-version", type=int)
    parser.add_argument("--verify-only", action="store_true", help="Check extracted bytes offline; no imports of the ML stack.")
    args = parser.parse_args(argv)
    require(re.fullmatch("[a-f0-9]{64}", args.payload_sha256), "Invalid payload SHA-256")
    row, ref = read_json(Path("row.json")), read_json(Path("reference.json"))
    validate_row(row, ref, Path("."))
    receipt = None
    if args.mode == "train":
        require(args.preflight_receipt is not None and args.verified_dataset_version == row["expected_dataset_version"],
                "Training requires the matching receipt and operator-verified dataset version")
        receipt = read_json(args.preflight_receipt)
        validate_receipt(receipt, row, args.payload_sha256, ref)
    if args.verify_only:
        print(json.dumps(dict(status="PACKAGE_VERIFIED_OFFLINE", run_id=row["run_id"], mode=args.mode,
                              payload_sha256=args.payload_sha256, dataset=row["dataset"], training_started=False)))
        return
    remote(args, row, ref, receipt)


if __name__ == "__main__":
    main()
