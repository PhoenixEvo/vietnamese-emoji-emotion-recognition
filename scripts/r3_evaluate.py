"""Validate three-seed bundles and evaluate pre-specified EmoViS branch contrasts on CPU.

Example: python scripts/r3_evaluate.py --reference-packet ../Reviewer03_C0_C1_seed42_20261127
  --cell F7 RUN42 RUN1 RUN7 --cell F8 RUN42 RUN1 RUN7 --output-dir FRESH_OUTPUT
All paths following --cell must be distinct, complete, verified per-seed run directories.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from . import emovis_cli as common
    from .r3_kaggle_entry import data_provenance, validate_receipt
else:
    import emovis_cli as common
    from r3_kaggle_entry import data_provenance, validate_receipt


SEEDS = (42, 1, 7)
PAIRS = (("C0", "C1"), ("F7", "F8"))
REFERENCE_SHA = "935e845bd2c586e39e16da89839eab6744e84009f983a67b24c112cd3b0a15e7"
METRICS = ("mf1_opt", "mf1_fix", "micro_f1", "map")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def json_hash(obj):
    value = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return common.sha256_bytes(value.encode("utf-8"))


@dataclass
class CanonicalData:
    reference_hash: str
    model_revision: str
    runtime: dict
    ids: dict
    targets: dict
    contract: dict


def load_canonical(packet, data_dir):
    contract = read_json(packet / "shared_contract.json")
    digest = json_hash(contract)
    require(digest == REFERENCE_SHA, "Unexpected R1 reference contract digest")
    protocol = read_json(packet / "pair_manifest.json")["common_protocol"]
    labels = list(common.EMOTION_LABELS)
    require(protocol["contract_sha256"] == digest and protocol["label_order"] == labels
            and read_json(packet / "label_order.json") == labels, "Reference identity or label order mismatch")
    ids, targets, seen = {}, {}, set()
    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.csv"
        record = contract["data"][split]
        require(common.sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n")) == record["csv_sha256"],
                f"{split} canonical CSV mismatch")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        ids[split] = [row["id"] for row in rows]
        require(len(set(ids[split])) == len(rows) == record["rows"] and seen.isdisjoint(ids[split])
                and json_hash(ids[split]) == record["ids_sha256"], f"{split} IDs mismatch")
        seen.update(ids[split])
        targets[split] = np.zeros((len(rows), len(labels)), dtype=np.uint8)
        for index, row in enumerate(rows):
            targets[split][index, ast.literal_eval(row["labels"])] = 1
        require(common.sha256_bytes(targets[split].tobytes()) == record["targets_sha256"], f"{split} targets mismatch")
    return CanonicalData(digest, contract["model_revision"], contract["runtime"], ids, targets, contract)


def fit_validation(probs, targets):
    return common.fit_per_class_thresholds_val_only(probs, targets, source_split="validation").astype(np.float32)


def scores(probs, targets, thresholds):
    common.validate_prob_target_arrays(probs, targets)
    require(thresholds.shape == (targets.shape[1],) and np.isfinite(thresholds).all()
            and np.all((0.15 <= thresholds) & (thresholds <= 0.85)), "Invalid threshold vector")
    pred = probs >= thresholds
    denom = lambda p: p.sum(axis=0) + targets.sum(axis=0)
    def macro(p):
        return float((2 * (p * targets).sum(axis=0) / np.maximum(1, denom(p))).mean())
    return dict(mf1_opt=macro(pred), mf1_fix=macro(probs >= 0.5),
                micro_f1=float(2 * (pred * targets).sum() / max(1, denom(pred).sum())),
                map=float(np.mean([common.average_precision_1d(y, p) for y, p in zip(targets.T, probs.T)])))


@dataclass
class SeedRun:
    path: Path
    seed: int
    identity: dict
    probs: dict
    metrics: dict


def validate_history(path, metadata, settings, metrics):
    with path.open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    count = len(history)
    require(0 < count <= settings["epochs"] and count == metrics["epochs_completed"], "Invalid epoch count")
    score, winner = -1.0, 0
    for epoch, row in enumerate(history, 1):
        value, loss = float(row["val_mf1_fixed_0_5"]), float(row["mean_batch_loss"])
        require(int(row["epoch"]) == epoch and 0 <= value <= 1 and math.isfinite(loss) and loss >= 0,
                "Invalid epoch history")
        improved = value > score
        if improved:
            score, winner = value, epoch
        stop = epoch - winner >= settings["early_stopping_patience"]
        decision = ("early_stop" if stop else "max_epochs" if epoch == settings["epochs"]
                    else "best" if improved else "continue")
        require(row["decision"] == decision and int(row["best_epoch"]) == winner
                and (epoch == count) == (decision in {"early_stop", "max_epochs"}), "Invalid epoch selection history")
    require(metrics["checkpoint_reloaded"] is True and metrics["stop_reason"] == decision
            and winner == metadata["best_epoch"] == metrics["best_epoch"]
            and math.isclose(score, metrics["best_val_mf1_fixed_0_5"], abs_tol=1e-12)
            and math.isclose(score, metrics["val"]["mf1_fix"], abs_tol=1e-12), "Winning epoch or reload mismatch")
    return score


def validate_r3_run(path, cell, data, metadata, checksum, verify, diagnostic):
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import torch
    from src.r3_training import SOURCE_FILES, make_objective, protocol_digest, validate_recipe

    config = read_json(path / "config.json")
    seed, run_id = metadata["seed"], metadata["run_id"]
    require(validate_recipe(config, seed, run_id) == cell, "R3 recipe/cell mismatch")
    expected_device = "cpu" if diagnostic else "cuda:0"
    require(metadata["device"] == expected_device and metadata["actual_tensor_devices"] == [expected_device]
            and metadata["tokenizer_is_fast"] is False and metadata["objective"] == "ASL+CB", "R3 execution profile mismatch")
    source = metadata["source_files_sha256"]
    require(set(source) == set(SOURCE_FILES) and all(map(valid_sha, source.values()))
            and source["scripts/run_decisive_ablations.py"] == data.contract["bundle_files"]["run_decisive_ablations.py"],
            "Invalid source fingerprints")
    require(metadata["data"] == data_provenance(data.contract)
            and metadata["model_files_sha256"] == data.contract["model_files"]
            and metadata["emoji2vec_sha256"] == data.contract["bundle_files"]["emoji2vec.bin"],
            "R3 input provenance mismatch")
    require(metadata["protocol_sha256"] == protocol_digest(metadata, config)
            and metadata["config_sha256"] == common.sha256_file(path / "config.json")
            and metadata["checkpoint_sha256"] == checksum, "R3 provenance mismatch")
    if not diagnostic:
        verify("preflight_receipt.json")
        require(metadata["runtime"] == data.runtime and metadata["visible_gpu_count"] == len(data.runtime["gpus"])
                and metadata["active_cuda_index"] == 0
                and metadata["active_gpu"] == data.runtime["gpus"][0]
                and metadata["preflight_sha256"] == common.sha256_file(path / "preflight_receipt.json"),
                "R3 runtime or preflight mismatch")
        receipt = read_json(path / "preflight_receipt.json")
        validate_receipt(receipt, dict(cell=cell, seed=seed, run_id=run_id, base_commit=metadata["source_commit"],
                                     config_sha256=metadata["input_config_sha256"],
                                     expected_dataset_version=metadata["operator_verified_dataset_version"]),
                         metadata["payload_sha256"], data.contract)
        require(all(receipt["files"][name] == sha for name, sha in source.items()), "R3 receipt source mismatch")
    weights = make_objective(data.targets["train"], config["loss"]).positive_class_weights.numpy()
    require(np.array_equal(np.asarray(metadata["cb_positive_weights"], dtype=np.float32), weights)
            and metadata["train_positive_counts"] == data.targets["train"].sum(axis=0).tolist(),
            "R3 training-only CB metadata mismatch")
    for name in ("training_history.csv", "train.log", "best_checkpoint.pt"):
        verify(name)
    require((path / "train.log").stat().st_size > 0, "Empty R3 training log")
    metrics = read_json(path / "metrics.json")
    require((metrics["experiment"], metrics["seed"]) == (cell, seed), "Metric identity mismatch")
    score = validate_history(path / "training_history.csv", metadata, config["training"], metrics)
    checkpoint = torch.load(path / "best_checkpoint.pt", weights_only=True, map_location="cpu", mmap=True)
    require((checkpoint["epoch"], checkpoint["seed"], checkpoint["experiment"], checkpoint["val_macro_f1"]) ==
            (metadata["best_epoch"], seed, cell, score), "R3 checkpoint identity mismatch")
    keys = checkpoint["model_state_dict"]
    require(("emoji_projection.2.weight" in keys and "fusion.3.weight" in keys) if cell == "F8"
            else ("classifier.weight" in keys and not any(k.startswith("emoji_projection.") for k in keys)),
            "Checkpoint branch architecture mismatch")
    return metadata["protocol_sha256"]


def load_run(path, cell, data, *, diagnostic=False):
    metadata = read_json(path / "metadata.json")
    expected_status = "CPU_DIAGNOSTIC" if diagnostic and cell in ("F7", "F8") else "COMPLETE"
    require(metadata["status"] == expected_status and metadata["config"] == cell, f"Incomplete or wrong cell: {path}")
    run_id, seed = metadata["run_id"], metadata["seed"]
    require(isinstance(run_id, str) and run_id.strip() and type(seed) is int and seed in SEEDS, f"Invalid run identity: {path}")
    require(metadata["contract_sha256"] == data.reference_hash and metadata["model_revision"] == data.model_revision,
            f"Wrong reference or model revision: {path}")
    require(bool(re.fullmatch("[a-f0-9]{40}", metadata["source_commit"])), f"Missing commit: {path}")
    checksums = read_json(path / "checksums.json")
    def verify(name):
        require(common.sha256_file(path / name) == checksums[name], f"Checksum mismatch: {path / name}")
    for name in ("metadata.json", "config.json", "metrics.json", "thresholds.npy"):
        verify(name)
    checkpoint_hash = checksums["best_checkpoint.pt"]
    require(valid_sha(checkpoint_hash), f"Invalid checkpoint reference: {path}")
    if cell in ("C0", "C1"):
        verify("contract.json")
        require(json_hash(read_json(path / "contract.json")) == data.reference_hash, "R1 contract mismatch")
        manifest = read_json(path / "manifest.json")
        receipt = read_json(path / "fresh_verification.json")
        require(manifest["config"] == cell and manifest["seed"] == seed and manifest["run_id"] == run_id
                and manifest["checkpoint_reference"]["sha256"] == checkpoint_hash, "R1 manifest mismatch")
        require(receipt["run_id"] == run_id and receipt["status"] == "VERIFIED"
                and all(receipt[key] == "PASS" for key in ("checkpoint", "ordered_ids", "targets", "validation_thresholds"))
                and receipt["contract_sha256"] == data.reference_hash
                and receipt["checksums_sha256"] == common.sha256_file(path / "checksums.json"), "Missing R1 verification receipt")
        require(metadata["runtime"] == data.runtime, "R1 runtime differs from the frozen contract")
        labels = manifest["common_protocol"]["label_order"]
        profile = data.reference_hash
    else:
        verify("labels.json")
        labels = read_json(path / "labels.json")
        profile = validate_r3_run(path, cell, data, metadata, checkpoint_hash, verify, diagnostic)
    if cell in ("C0", "C1") and (path / "best_checkpoint.pt").is_file():
        verify("best_checkpoint.pt")
    require(labels == list(common.EMOTION_LABELS), "Incorrect label order")
    thresholds = np.load(path / "thresholds.npy", allow_pickle=False)
    require(thresholds.shape == (common.NUM_LABELS,) and np.isfinite(thresholds).all()
            and np.all((thresholds >= 0.15) & (thresholds <= 0.85)), "Invalid threshold vector")
    saved_metrics = read_json(path / "metrics.json")
    probs, per_split = {}, {}
    for split in ("val", "test"):
        for name in (f"{split}_sample_ids.npy", f"targets_{split}.npy", f"probs_{split}.npy"):
            verify(name)
        ids = np.load(path / f"{split}_sample_ids.npy", allow_pickle=False)
        y = np.load(path / f"targets_{split}.npy", allow_pickle=False)
        require(ids.dtype.kind == "U" and ids.shape == (len(data.ids[split]),)
                and ids.tolist() == data.ids[split] and np.array_equal(y, data.targets[split]), f"{split} IDs/targets mismatch")
        p = np.load(path / f"probs_{split}.npy", allow_pickle=False)
        require(p.dtype == np.float32 and p.shape == y.shape and np.isfinite(p).all()
                and np.all((p >= 0) & (p <= 1)), f"Invalid {split} probabilities")
        if split == "val":
            require(np.array_equal(thresholds, fit_validation(p, y)), "Unverified validation thresholds")
        probs[split] = p
        per_split[split] = scores(p, y, thresholds)
        for key, observed in per_split[split].items():
            require(math.isclose(observed, saved_metrics[split][key], rel_tol=0, abs_tol=1e-7), f"{split} {key} mismatch")
    identity = dict(run_id=run_id, seed=seed, cell=cell, protocol_sha256=profile,
                    source_commit=metadata["source_commit"], checkpoint_sha256=checkpoint_hash,
                    checksums_sha256=common.sha256_file(path / "checksums.json"))
    return SeedRun(path, seed, identity, probs, per_split)


def make_ensemble(runs, data):
    require(len(runs) == 3 and {r.seed for r in runs} == set(SEEDS), "Expected one run for each seed 42/1/7")
    require(len({r.identity["run_id"] for r in runs}) == 3 and len({r.path.resolve() for r in runs}) == 3,
            "Duplicate source run")
    for field in ("cell", "protocol_sha256", "source_commit"):
        require(len({r.identity[field] for r in runs}) == 1, f"Mixed {field} in ensemble")
    by_seed = {r.seed: r for r in runs}
    avg = {s: np.mean(np.stack([by_seed[k].probs[s] for k in SEEDS]), axis=0, dtype=np.float32)
           for s in ("val", "test")}
    thresholds = fit_validation(avg["val"], data.targets["val"])
    return avg, thresholds, scores(avg["test"], data.targets["test"], thresholds)

class BootstrapSystem:
    """Reuse each label's ranking and tied-score groups across paired row draws."""

    def __init__(self, probs, targets, thresholds):
        pred = probs >= thresholds
        self.tp = (pred * targets).astype(np.int32)
        self.f1_denom = pred.astype(np.int32) + targets.astype(np.int32)
        self.rankings = []
        for y, p in zip(targets.T, probs.T):
            if y.any():
                order = np.argsort(-p, kind="stable")
                ends = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
                self.rankings.append((order, ends, y[order]))

    def evaluate(self, weights):
        tp = weights @ self.tp
        mf1 = (2 * tp / np.maximum(1, weights @ self.f1_denom)).mean(axis=1)
        ap = np.zeros(len(weights), dtype=np.float64)
        for order, ends, labels in self.rankings:
            ranked_weights = weights[:, order]
            totals = np.cumsum(ranked_weights, axis=1, dtype=np.int32)[:, ends]
            positives = np.cumsum(ranked_weights * labels, axis=1, dtype=np.int32)[:, ends]
            increments = np.diff(positives, axis=1, prepend=0)
            ap += (increments * (positives / np.maximum(1, totals))).sum(axis=1) / np.maximum(1, positives[:, -1])
        return np.column_stack((mf1, ap / self.tp.shape[1]))


def paired_bootstrap(ref, candidate, targets, draws, rng_seed):
    """ref and candidate are (continuous test probabilities, frozen validation thresholds)."""
    require(draws > 0 and len(targets) > 0, "Bootstrap requires positive draws and nonempty test data")
    ref_system = BootstrapSystem(ref[0], targets, ref[1])
    cand_system = BootstrapSystem(candidate[0], targets, candidate[1])
    def delta(weights):
        return cand_system.evaluate(weights) - ref_system.evaluate(weights)
    n = len(targets)
    observed = delta(np.ones((1, n), dtype=np.int32))[0]
    rng = np.random.default_rng(rng_seed)
    result = np.empty((draws, 2), dtype=np.float64)
    for start in range(0, draws, 24):
        count = min(24, draws - start)
        indices = rng.integers(n, size=(count, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in indices]).astype(np.int32)
        result[start:start + count] = delta(weights)
    lower, upper = np.quantile(result, (0.025, 0.975), axis=0)
    # Center at the observed difference to approximate the null distribution.
    p = (1 + np.sum(np.abs(result - observed) >= np.abs(observed), axis=0)) / (draws + 1)
    rows = [dict(metric=metric, point_delta=float(observed[i]), bootstrap_mean=float(result[:, i].mean()),
                 ci_low=float(lower[i]), ci_high=float(upper[i]), p_raw=float(p[i]))
            for i, metric in enumerate(("mf1_opt", "map"))]
    return rows, result


def holm(rows):
    running_max = 0.0
    for i, row in enumerate(sorted(rows, key=lambda item: item["p_raw"])):
        running_max = max(running_max, min(1.0, (len(rows) - i) * row["p_raw"]))
        row["p_holm"] = running_max


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args, data):
    out = args.output_dir
    ensembles, sources, per_seed, matched, comparisons = {}, {}, [], [], []
    require(0 < args.draws and args.rng_seed >= 0, "Require positive draws and nonnegative RNG seed")
    seen = set()
    for cell, *paths in args.cell:
        require(cell in {"C0", "C1", "F7", "F8"} and cell not in ensembles, f"Unexpected or repeated cell: {cell}")
        runs = [load_run(Path(path), cell, data, diagnostic=args.diagnostic) for path in paths]
        avg, thresholds, ensemble_metrics = make_ensemble(runs, data)
        src = [r.identity for r in runs]
        current_ids = {r.identity["run_id"] for r in runs}
        require(not seen.intersection(current_ids), "Run ID reused across cells")
        seen.update(current_ids)
        sources[cell] = src
        ensembles[cell] = (avg["test"], thresholds)
        ensemble_dir = out / cell
        ensemble_dir.mkdir()
        for split in ("val", "test"):
            np.save(ensemble_dir / f"probs_{split}.npy", avg[split])
            np.save(ensemble_dir / f"{split}_sample_ids.npy", np.asarray(data.ids[split], dtype=str))
            np.save(ensemble_dir / f"targets_{split}.npy", data.targets[split])
        np.save(ensemble_dir / "thresholds.npy", thresholds)
        save_json(ensemble_dir / "labels.json", list(common.EMOTION_LABELS))
        save_json(ensemble_dir / "sources.json", src)
        save_json(ensemble_dir / "metrics.json", {"val": scores(avg["val"], data.targets["val"], thresholds),
                                                 "test": ensemble_metrics})
        for r in runs:
            per_seed.append(dict(cell=cell, seed=r.seed, run_id=r.identity["run_id"], **r.metrics["test"]))
        for metric in METRICS:
            values = [r.metrics["test"][metric] for r in runs]
            matched.append(dict(cell=cell, metric=metric, seed_mean=float(np.mean(values)),
                                seed_sample_sd=float(np.std(values, ddof=1)), ensemble=ensemble_metrics[metric]))
    for ref, cand in PAIRS:
        if ref not in ensembles or cand not in ensembles:
            continue
        for field in ("source_commit", "protocol_sha256"):
            require(sources[ref][0][field] == sources[cand][0][field], f"Unmatched {ref}/{cand} {field}")
        name = f"{cand}-{ref}"
        pair_rows, samples = paired_bootstrap(ensembles[ref], ensembles[cand], data.targets["test"],
                                             args.draws, args.rng_seed)
        np.save(out / f"bootstrap_{name}.npy", samples)
        comparisons.extend(dict(contrast=name, **row, p_holm=None) for row in pair_rows)
    complete = len(comparisons) == 4
    if complete:
        holm(comparisons)
    save_csv(out / "per_seed_results.csv", per_seed, ("cell", "seed", "run_id", *METRICS))
    save_csv(out / "matched_results.csv", matched, ("cell", "metric", "seed_mean", "seed_sample_sd", "ensemble"))
    save_csv(out / "paired_tests.csv", comparisons,
             ("contrast", "metric", "point_delta", "bootstrap_mean", "ci_low", "ci_high", "p_raw", "p_holm"))
    save_json(out / "bootstrap_manifest.json", dict(
        reference_sha256=data.reference_hash, model_revision=data.model_revision, seeds=list(SEEDS),
        sources=sources, draws=args.draws, production_draws=10000, rng_seed=args.rng_seed,
        rng="NumPy default_rng/PCG64; each draw samples N aligned test rows uniformly with replacement",
        numpy_version=np.__version__, python_version=sys.version, cli_sha256=common.sha256_file(Path(__file__)),
        metric_module_sha256=common.sha256_file(Path(common.__file__)),
        thresholds="Each ensemble fits its per-label thresholds on mean validation probabilities, then freezes them.",
        metrics="All 28 labels. Undefined F1 and AP contribute zero. AP groups ties and uses continuous scores.",
        estimand="Candidate minus reference test metric of the three-checkpoint probability ensemble. "
                 "Paired uncertainty is conditional on these fitted checkpoints and thresholds.",
        ci="Marginal 95% percentile interval over paired test rows; does not include training-seed uncertainty.",
        p_method="Approximate two-sided centered paired bootstrap under null delta=0, "
                 "(1 + count(abs(delta_star - point_delta) >= abs(point_delta))) / (B + 1).",
        family=["C1-C0/mf1_opt", "C1-C0/map", "F8-F7/mf1_opt", "F8-F7/map"],
        correction="Holm across all four tests; pending if either pair is unavailable.",
        family_complete=complete, array_columns=["mf1_opt", "map"]))
    interpretation = [
        "# Full-test branch contrasts", "",
        "Each contrast measures adding the emoji branch and its fusion capacity within one objective.",
        "The comparison across objectives includes changes to both the objective and its weighting.",
        "An isolated loss effect, isolated weighting effect, or four-cell interaction is not estimated here.", "",
        f"Available three-seed cells: {', '.join(ensembles)}. Bootstrap draws: {args.draws}.",
        "See matched_results.csv for ensemble scores and separate sample SDs over three seed-level metrics.",
        "See paired_tests.csv for signed point differences and conditional, pointwise 95% intervals.",
        "Multiplicity adjustment: " + ("Holm over four full-test hypotheses." if complete else "pending both pairs.")]
    if args.diagnostic or args.draws != 10000:
        interpretation.append("Diagnostic analysis. These outputs are excluded from the scientific results.")
    (out / "four_cell_interpretation.md").write_text("\n".join(interpretation) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-packet", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/vigoemotions")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell", nargs=4, action="append", metavar=("CELL", "RUN_A", "RUN_B", "RUN_C"))
    mode.add_argument("--verify-run", nargs=2, action="append", metavar=("CELL", "RUN"))
    parser.add_argument("--diagnostic", action="store_true", help="Read CPU_DIAGNOSTIC R3 bundles as synthetic inputs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--rng-seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = dict(status="RUNNING", argv=list(sys.argv if argv is None else [str(Path(__file__)), *argv]),
                  python_executable=sys.executable, cwd=str(Path.cwd()))
    manifest = args.output_dir / "evaluation_status.json"
    save_json(manifest, status)
    try:
        data = load_canonical(args.reference_packet, args.data_dir)
        if args.verify_run:
            runs = [load_run(Path(path), cell, data, diagnostic=args.diagnostic) for cell, path in args.verify_run]
            save_json(args.output_dir / "verified_runs.json", [
                {"path": str(run.path), **run.identity, "metrics": run.metrics} for run in runs])
        else:
            evaluate(args, data)
        status.update(status="CPU_DIAGNOSTIC" if args.diagnostic else "COMPLETE", exit_code=0, files={
            p.relative_to(args.output_dir).as_posix(): common.sha256_file(p)
            for p in sorted(args.output_dir.rglob("*")) if p.is_file() and p != manifest})
    except Exception as exc:
        status.update(status="FAILED", exit_code=1, error=str(exc), traceback=traceback.format_exc())
        save_json(manifest, status)
        raise
    save_json(manifest, status)
    print(f"Evaluation complete: {manifest}")


if __name__ == "__main__":
    main()
