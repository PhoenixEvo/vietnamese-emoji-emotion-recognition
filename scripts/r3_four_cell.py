"""Audit local R1 packets and run the frozen four-cell evaluation on CPU."""
import argparse
import csv
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r3_evaluate as ev

KNOWN_CONTRACT = "a280f2a2222d2df3701475ce9d2e7b56bed84b9c15087faa18a297e45e7822c3"
META_KEYS = {"campaign", "protocol_version", "logging_schema", "run_id_prefix",
             "parent_contract_sha256", "scientific_contract_sha256"}
CHECKPOINT = "best_checkpoint.pt"
CELLS = ("C0", "C1", "F7", "F8")
SEEDS = ev.SEEDS
CHECK = ev.require
READ = ev.read_json
FILE_HASH = ev.common.sha256_file
STANDARD = ev.load_run


def command_flag(argv, flag):
    CHECK(argv.count(flag) == 1, f"Missing or repeated flag {flag}")
    return argv[argv.index(flag) + 1]


def zip_check(archive, extracted):
    with ZipFile(archive) as source:
        names = [member.filename for member in source.infolist() if not member.is_dir()]
        paths = [PurePosixPath(name) for name in names]
        CHECK(len(set(names)) == len(names) and all(not path.is_absolute() and ".." not in path.parts
              and "\\" not in str(path) and ":" not in str(path) for path in paths), "Unsafe ZIP inventory")
        disk = {p.relative_to(extracted).as_posix() for p in extracted.rglob("*") if p.is_file()}
        CHECK(set(names) == disk and source.testzip() is None, f"{archive.name}: archive inventory or CRC mismatch")
        CHECK(all(source.read(name) == (extracted / name).read_bytes() for name in names),
              f"{archive.name}: extracted bytes differ")
    return {"sha256": FILE_HASH(archive), "bytes": archive.stat().st_size, "members_verified": len(names)}


def check_package(path, extra=()):
    checksums = READ(path / "checksums.json")
    CHECK(ev.valid_sha(checksums[CHECKPOINT]) and all(ev.valid_sha(h) for h in checksums.values()),
          f"{path.name}: malformed hashes")
    absent = {name for name in checksums if not (path / name).is_file()}
    CHECK(absent <= {CHECKPOINT}, f"{path.name}: missing hash-covered artifacts {absent}")
    CHECK(all(FILE_HASH(path / name) == digest for name, digest in checksums.items() if name not in absent),
          f"{path.name}: artifact hash differs")
    if extra:
        CHECK({item.name for item in path.iterdir() if item.is_file()} == (set(checksums) - absent) | set(extra),
              f"{path.name}: unexpected bundle files")
    return checksums, absent


def history(path, cell, seed, metadata, config, metrics, log):
    columns = ("config", "seed", "epoch", "max_epochs", "train_loss", "val_macro_f1_fixed_0_5")
    with (path / "epoch_history.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        CHECK(tuple(reader.fieldnames) == columns, "Unexpected epoch-history columns")
        history = list(reader)
    sequence = [json.loads(line) for line in (path / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()]
    CHECK(len(history) == len(sequence) and 0 < len(history) <= config["epochs"], "Invalid history count")
    best, best_epoch, final_reason = -1, 0, None
    log_epochs = re.findall(rf"\[{cell}/seed_{seed}\] epoch (\d+)/(\d+) \| train_loss=([\d.]+) \| val_MF1_fix=([\d.]+)", log)
    CHECK(len(log_epochs) == len(history), "Training log does not cover every epoch")
    for epoch, (csv_row, json_row, log_row) in enumerate(zip(history, sequence, log_epochs), 1):
        parsed = {k: csv_row[k] if k == "config" else int(csv_row[k]) if k in columns[1:4] else float(csv_row[k])
                  for k in columns}
        loss, score = parsed["train_loss"], parsed["val_macro_f1_fixed_0_5"]
        CHECK(parsed == json_row and (parsed["config"], parsed["seed"], parsed["epoch"], parsed["max_epochs"])
              == (cell, seed, epoch, config["epochs"]) and math.isfinite(loss) and loss >= 0 and 0 <= score <= 1,
              "Epoch history formats or identity differ")
        CHECK((int(log_row[0]), int(log_row[1])) == (epoch, config["epochs"])
              and abs(float(log_row[2]) - loss) <= 0.00005 + 1e-12
              and abs(float(log_row[3]) - score) <= 0.00005 + 1e-12, "Log/epoch metrics differ")
        if score > best:
            best, best_epoch = score, epoch
        final_reason = ("early_stopping" if epoch - best_epoch >= config["patience"] else
                        "max_epochs" if epoch == config["epochs"] else None)
        CHECK((final_reason is not None) == (epoch == len(history)), "Early-stop rules do not match log")
    summary = {"config": cell, "seed": seed, "max_epochs": config["epochs"], "patience": config["patience"],
               "epochs_completed": len(history), "best_epoch": best_epoch, "best_val_macro_f1_fixed_0_5": best,
               "stopping_reason": final_reason}
    CHECK(summary == READ(path / "history_summary.json") == metadata["epoch_history"]
          and best_epoch == config["best_epoch"] == metadata["best_epoch"] == metrics["best_epoch"]
          and abs(best - metrics["val"]["mf1_fix"]) <= 1e-12
          and f"[{cell}/seed_{seed}] Loading best checkpoint from epoch {best_epoch}" in log,
          "Checkpoint selection, reload, or summary mismatch")
    return summary


def new_run(path, cell, seed, data, directory, seed42_packet):
    checksums, missing = check_package(path, {"checksums.json"})
    metadata = READ(path / "metadata.json")
    contract = READ(path / "contract.json")
    config = READ(path / "config.json")
    metrics = READ(path / "metrics.json")
    parent = data.contract
    digest = ev.json_hash(contract)
    CHECK(digest == metadata["contract_sha256"] == KNOWN_CONTRACT
          and contract["parent_contract_sha256"] == data.reference_hash, "Unbound P02 contract")
    common_fields = set(parent) - {"campaign", "bundle_files"}
    CHECK(set(contract) == set(parent) | META_KEYS
          and all(contract[key] == parent[key] for key in common_fields),
          "P02 scientific fields differ from frozen seed-42 contract")
    wrapper_keys = {"kaggle_runner.py", "p02_logging.py"}
    CHECK(set(contract["bundle_files"]) == set(parent["bundle_files"]) | {"p02_logging.py"}
          and {k:v for k,v in contract["bundle_files"].items() if k not in wrapper_keys}
          == {k:v for k,v in parent["bundle_files"].items() if k not in wrapper_keys}
          and all(ev.valid_sha(contract["bundle_files"][k]) for k in wrapper_keys),
          "P02 training source, config or resource fingerprints differ")
    run_id = f"R1V2-p02-rerun-20261127-{cell}-s{seed}"
    CHECK(metadata["config"] == config["experiment"] == metrics["experiment"] == cell
          and metadata["seed"] == config["seed"] == metrics["seed"] == seed and metadata["run_id"] == run_id
          and metadata["status"] == "COMPLETE" and metadata["source_commit"] == parent["source_commit"]
          and metadata["model_revision"] == data.model_revision and metadata["runtime"] == data.runtime
          and metadata["protocol_version"] == contract["protocol_version"] == 2
          and metadata["campaign"] == contract["campaign"] == "p02-rerun-20261127"
          and metadata["logging_schema"] == contract["logging_schema"] == "p02.epochs.v1",
          f"{run_id}: wrong execution identity or runtime")
    yaml_file = "c0_text_wbce.yaml" if cell == "C0" else "c1_emoji2vec_wbce.yaml"
    recipe = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    CHECK(checksums["config.yaml"] == parent["bundle_files"][yaml_file]
          and all(recipe[name] == parent["configs"][cell][name] for name in ("model", "preprocessing", "loss", "training", "thresholds")),
          f"{run_id}: canonical config drift")
    def scientific_config(obj):
        result = {k: v for k,v in obj.items() if k not in ("seed", "best_epoch", "model_kwargs")}
        result["model_kwargs"] = {k: v for k,v in obj["model_kwargs"].items() if k != "model_name"}
        return result
    old_path = seed42_packet / f"{cell}_seed42"
    CHECK(scientific_config(config) == scientific_config(READ(old_path / "config.json"))
          and (path / "pip_freeze.txt").read_bytes() == (old_path / "pip_freeze.txt").read_bytes(),
          f"{run_id}: resolved training settings or full pip freeze differ from seed 42")

    approval = READ(path / "approval.json")
    receipt_path = directory / "execution_receipt.json"
    receipt = READ(receipt_path)
    commands = receipt["commands"]
    CHECK(receipt["status"] == "COMPLETE" and len(commands) == 1 and commands[0]["exit_code"] == 0
          and receipt["host"] == metadata["host"]
          and receipt["script_sha256"] == contract["bundle_files"]["kaggle_runner.py"]
          and approval["contract_sha256"] == digest and approval["parent_contract_sha256"] == data.reference_hash
          and run_id in approval["run_ids"] and approval["lead_shared_contract_confirmed"] is True,
          f"{run_id}: execution receipt or approval does not bind the run")
    argv = commands[0]["argv"]
    CHECK(argv[1:] == metadata["argv"] and command_flag(argv, "--config") == cell
          and command_flag(argv, "--seed") == str(seed) and run_id in command_flag(argv, "--output")
          and command_flag(argv, "--model-dir") == config["model_kwargs"]["model_name"],
          f"{run_id}: launched command differs from resolved metadata")
    stdout = directory / "train_stdout.log"
    stdout_info = receipt["log_files"]["train_stdout.log"]
    log = (path / "train.log").read_text(encoding="utf-8")
    stdout_text = stdout.read_text(encoding="utf-8")
    CHECK(FILE_HASH(stdout) == stdout_info["sha256"] and stdout.stat().st_size == stdout_info["bytes"]
          and all(line in stdout_text for line in log.splitlines() if line)
          and "Starting training on cuda" in log and "Scheduler: warmup 517 / total 6204 steps" in log,
          f"{run_id}: receipt log hash or runtime log differs")
    history_summary = history(path, cell, seed, metadata, config, metrics, log)
    thresholds = np.load(path / "thresholds.npy", allow_pickle=False)
    CHECK(thresholds.shape == (28,) and thresholds.dtype == np.float32 and np.isfinite(thresholds).all()
          and np.all((thresholds >= .15) & (thresholds <= .85)), "Invalid threshold vector")
    probs, scores = {}, {}
    for split in ("val", "test"):
        ids = np.load(path / f"{split}_sample_ids.npy", allow_pickle=False)
        y = np.load(path / f"targets_{split}.npy", allow_pickle=False)
        p = np.load(path / f"probs_{split}.npy", allow_pickle=False)
        CHECK(ids.dtype.kind == "U" and ids.shape == (len(data.ids[split]),)
              and ids.tolist() == data.ids[split] and np.array_equal(y, data.targets[split])
              and y.dtype in (np.dtype("int8"), np.dtype("uint8"))
              and p.dtype == np.float32 and p.shape == y.shape and np.isfinite(p).all()
              and np.all((p >= 0) & (p <= 1)), f"{run_id}: alignment or invalid probabilities ({split})")
        if split == "val":
            CHECK(np.array_equal(thresholds, ev.fit_validation(p, y)), f"{run_id}: validation-only thresholds differ")
        probs[split] = p
        scores[split] = ev.scores(p, y, thresholds)
        CHECK(all(abs(value - metrics[split][key]) <= 1e-12 for key, value in scores[split].items()),
              f"{run_id}: recomputed scores differ")
    identity = dict(cell=cell, seed=seed, run_id=run_id, protocol_sha256=data.reference_hash,
                    source_commit=metadata["source_commit"], checkpoint_sha256=checksums[CHECKPOINT],
                    checksums_sha256=FILE_HASH(path / "checksums.json"), actual_contract_sha256=digest,
                    execution_receipt_sha256=FILE_HASH(receipt_path),
                    checkpoint_evidence="producer hash and logged reload; local binary absent" if missing else "local checksum")
    audit = dict(**identity,
                 verified_fields=sorted(common_fields), raw_contract_sha256=checksums["contract.json"],
                 wrapper_sha256=receipt["script_sha256"], logging_helper_sha256=contract["bundle_files"]["p02_logging.py"],
                 resolved_config_sha256=checksums["config.json"], pip_freeze_sha256=checksums["pip_freeze.txt"],
                 history=history_summary, thresholds_refit="EXACT", scores=scores,
                 checkpoint_binary_present=not bool(missing), execution_receipt_scope="command status and stdout only")
    return ev.SeedRun(path, seed, identity, probs, scores), audit


def verify_files(root, entries):
    missing = []
    for name, digest in entries.items():
        relative = PurePosixPath(name)
        CHECK(ev.valid_sha(digest) and relative.parts and not relative.is_absolute()
              and ".." not in relative.parts and chr(92) not in name and ":" not in name,
              f"Invalid checksum entry: {name}")
        path = root / relative
        if path.is_file():
            CHECK(FILE_HASH(path) == digest, f"Packet member hash differs: {name}")
        else:
            missing.append(name)
    return sorted(missing)


def canonical_packet(packet, data):
    inventory = packet / "input_sha256.json"
    entries = READ(inventory)
    CHECK(not verify_files(packet, entries), "Incomplete P02 delivery")
    canonical = packet / "canonical"
    contract = READ(canonical / "prepared/contract.json")
    manifest = canonical / "result_manifest.json"
    provider = READ(manifest)["files"]
    omitted = verify_files(canonical, provider)
    verification = READ(canonical / "evaluation/handoff_manifest.json")
    runs = {f"R1V2-p02-rerun-20261127-{cell}-s{seed}": (cell, seed)
            for cell in ("C0", "C1") for seed in SEEDS}
    allowed_absent = {f"downloads/{rid}/runs/{cell}/seed_{seed}/{CHECKPOINT}"
                      for rid, (cell, seed) in runs.items()}
    allowed_absent |= {"input_manifest.json", "frozen_source/kaggle_runner.py",
                       "frozen_source/p02_logging.py", "frozen_source/run_decisive_ablations.py"}
    CHECK(all(name in allowed_absent
              or re.fullmatch(r"logging_smoke_[0-9TZ]+/(epoch_history[.]jsonl|train[.]log)", name)
              for name in omitted), "Unexpected missing P02 result files")
    CHECK(ev.json_hash(contract) == KNOWN_CONTRACT
          and READ(canonical / "parent_contract.json") == data.contract
          and verification["contract_sha256"] == KNOWN_CONTRACT
          and verification["source_commit"] == data.contract["source_commit"]
          and verification["model_revision"] == data.model_revision
          and set(verification["data"]) == set(data.ids)
          and all(verification["data"][split] == {**data.contract["data"][split], "ids": ids}
                  for split, ids in data.ids.items())
          and verification["label_order"] == {str(i): label for i, label in enumerate(ev.common.EMOTION_LABELS)}
          and set(verification["run_verifications"]) == set(runs)
          and not verify_files(canonical / "evaluation", verification["files"]),
          "P02 reference, label order or ensemble handoff mismatch")
    preflight = READ(canonical / "preflight.json")
    state = READ(canonical / "state.json")
    CHECK(preflight["status"] == "PASS" and preflight["contract_sha256"] == KNOWN_CONTRACT
          and preflight["runtime"] == data.runtime and preflight["source_data_config_model_hashes"] == "PASS"
          and state["p0_02"] == "COMPLETE" and state["contract_sha256"] == KNOWN_CONTRACT
          and len(state["jobs"]) == 6
          and {job["run_id"]: (job["config"], job["seed"]) for job in state["jobs"]} == runs
          and all(job["status"] == "VERIFIED" for job in state["jobs"]),
          "P02 campaign state or preflight mismatch")
    return canonical, verification, dict(input_manifest_sha256=FILE_HASH(inventory),
        delivered_files_checked=len(entries), producer_manifest_sha256=FILE_HASH(manifest),
        producer_files_checked=len(provider) - len(omitted), producer_files_absent=omitted)


def canonical_run(canonical, verification, cell, seed, data, reference):
    run_id = f"R1V2-p02-rerun-20261127-{cell}-s{seed}"
    directory = canonical / "downloads" / run_id
    path = directory / "runs" / cell / f"seed_{seed}"
    run, audit = new_run(path, cell, seed, data, directory, reference)
    verified_file = canonical / "verified" / f"{run_id}.json"
    receipt = READ(verified_file)
    CHECK(FILE_HASH(verified_file) == verification["run_verifications"][run_id]
          and receipt["run_id"] == run_id and receipt["status"] == "VERIFIED"
          and receipt["contract_sha256"] == KNOWN_CONTRACT and receipt["protocol_version"] == 2
          and receipt["checksums_sha256"] == run.identity["checksums_sha256"]
          and receipt["best_epoch"] == audit["history"]["best_epoch"]
          and all(receipt["metrics"][split] == READ(path / "metrics.json")[split] for split in ("val", "test")),
          f"{run_id}: producer verification receipt mismatch")
    CHECK(all(receipt[key] == "PASS" for key in
              ("checkpoint", "epoch_history", "ordered_ids", "targets", "validation_thresholds")),
          f"{run_id}: incomplete producer verification")
    audit["verification_receipt_sha256"] = FILE_HASH(verified_file)
    audit["checkpoint_evidence"] = ("local checksum and producer verification" if audit["checkpoint_binary_present"]
                                    else "producer checkpoint verification, expected SHA-256 and logged reload; binary absent")
    return run, audit


def old_r1(path, cell, data):
    run = STANDARD(path, cell, data)
    checksums, absent = check_package(path)
    metadata, receipt, manifest = (READ(path / name) for name in ("metadata.json", "fresh_verification.json", "manifest.json"))
    CHECK(READ(path / "contract.json") == data.contract
          and receipt["metrics"] == run.metrics
          and manifest["common_protocol"]["label_order"] == list(ev.common.EMOTION_LABELS)
          and metadata["source_commit"] == data.contract["source_commit"]
          and metadata["best_epoch"] == receipt["best_epoch"], f"{cell} seed 42 provenance mismatch")
    return run, dict(**run.identity, actual_contract_sha256=data.reference_hash,
                     checkpoint_evidence="prior Reviewer 1 full CPU verification receipt",
                     verification_receipt_sha256=FILE_HASH(path / "fresh_verification.json"),
                     checkpoint_binary_present=not bool(absent), best_epoch=receipt["best_epoch"],
                     train_log_bytes=(path / "train.log").stat().st_size, thresholds_refit="EXACT", scores=run.metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-packet", type=Path, required=True,
                        help="Frozen R1 seed-42 packet")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--canonical-p02", type=Path, help="December 2 P02 discrepancy delivery root")
    source.add_argument("--r1-p02-packet", type=Path,
                        help="Legacy mixed-campaign replay only: original R1 seed 1 and 7 ZIPs")
    parser.add_argument("--r3-bundles", type=Path,
                        help="Directory containing six bundles as F7/{42,1,7} and F8/{42,1,7}. "
                             "Defaults to the archived worktree paths in run_provenance.json.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/vigoemotions")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Fresh directory for the audit, evaluator and output verification")
    options = parser.parse_args()
    workspace = options.output_dir
    workspace.mkdir(parents=True, exist_ok=False)
    data = ev.load_canonical(options.reference_packet, options.data_dir)
    packet = canonical_packet(options.canonical_p02, data) if options.canonical_p02 else None
    r3_registry = READ(ROOT / "reports/reviewer03/evidence/run_provenance.json")["runs"]
    checks = {}
    run_paths = {}
    cache = {}
    for cell in CELLS:
        run_paths[cell] = []
        for seed in SEEDS:
            if cell in {"C0", "C1"}:
                if packet:
                    canonical, verification, _ = packet
                    run, audit = canonical_run(canonical, verification, cell, seed, data, options.reference_packet)
                    path = run.path
                elif seed == 42:
                    path = options.reference_packet / f"{cell}_seed42"
                    run, audit = old_r1(path, cell, data)
                else:
                    directory = options.r1_p02_packet / f"{cell}_seed_{seed}"
                    path = directory / "runs" / cell / f"seed_{seed}"
                    archive = directory.with_suffix(".zip")
                    archive_record = zip_check(archive, directory)
                    run, audit = new_run(path, cell, seed, data, directory, options.reference_packet)
                    audit.update(zip=archive_record, archive=archive.name)
            else:
                row, = [row for row in r3_registry if row["cell"] == cell and row["seed"] == seed]
                if options.r3_bundles:
                    path = options.r3_bundles / cell / str(seed)
                else:
                    path = ROOT / row["archive_lookup"]["local_bundle_from_repo_root"]
                run = STANDARD(path, cell, data)
                CHECK(all(run.identity[key] == row[key] for key in run.identity), f"{cell}/{seed}: wrong R3 provenance")
                audit = dict(**run.identity, checkpoint_evidence="local checksum, CPU checkpoint load and epoch verified",
                             checkpoint_binary_present=True, thresholds_refit="EXACT", scores=run.metrics)
            cache[path.resolve(), cell] = run
            run_paths[cell].append(str(path))
            checks[f"{cell}/{seed}"] = audit
            print(f"{cell}/{seed} verified predictions and thresholds", flush=True)
    CHECK(len(cache) == len({item["run_id"] for item in checks.values()}) == 12, "Runs repeat")
    CHECK(len({item["checkpoint_sha256"] for item in checks.values()}) == 12, "Checkpoint identities repeat")
    CHECK(all(checks[f"{cell}/{seed}"]["source_commit"] == data.contract["source_commit"]
              for seed in SEEDS for cell in CELLS), "Mixed source commit")
    ev.save_json(workspace / "input_audit.json", dict(status="PASS", runs=checks, parent_contract=data.reference_hash,
        campaign_scope="canonical_p02" if packet else "legacy_mixed_campaign_superseded",
        packet_hashes=packet[2] if packet else None, new_contract=KNOWN_CONTRACT,
        admission_policy="P02 admitted by equal validated scientific fields and checks, preserving actual hashes. "
        "Canonical mode uses six P02 reruns; legacy mode is historical only.",
        wrapper_source_available=False, logging_helper_source_available=False,
        new_wrapper_behavior_limit="Wrapper and logging-helper source are absent from the packet, so logging-only source changes "
        "cannot be independently checked. The shared training implementation hash, resources, resolved recipe, "
        "runtime, approval, argv, history and predictions agree with the frozen baseline."))
    args = ["--reference-packet", str(options.reference_packet), "--data-dir", str(options.data_dir)]
    for cell in CELLS:
        args += ["--cell", cell, *run_paths[cell]]
    args += ["--output-dir", str(workspace / "evaluation"), "--draws", "10000", "--rng-seed", "42"]
    ev.save_json(workspace / "evaluator_invocation.json", dict(argv=args, evaluator="scripts/r3_evaluate.py",
        adapter="validated selections supplied in memory; no source packet or evaluator modifications"))
    def lookup(path, cell, accepted_data, *, diagnostic=False):
        CHECK(not diagnostic and accepted_data.reference_hash == data.reference_hash, "Invalid replay reference")
        return cache[path.resolve(), cell]
    with patch.object(ev, "load_run", lookup):
        ev.main(args)


if __name__ == "__main__":
    main()
