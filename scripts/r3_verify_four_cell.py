"""Cross-check four-cell figures and the prior F7/F8 replay with independent metric formulas."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "reports/reviewer03/evidence"
SEEDS = (42, 1, 7)
CELLS = ("C0", "C1", "F7", "F8")
FAMILIES = ("C1-C0", "F8-F7")
PAIRED_METRICS = ("mf1_opt", "map")


def rd(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    return abs(float(left) - float(right)) <= 1e-12


def randomstate_macro_f1(truth, baseline, treatment, draws=10000):
    """Independently replay the R1 centered test with its legacy row stream."""
    matrix = np.concatenate([truth * baseline, truth + baseline, truth * treatment, truth + treatment], axis=1)
    matrix = matrix.astype(np.float64)

    def difference(counts):
        tp0, den0, tp1, den1 = np.split(counts, 4, axis=-1)
        f0 = (2 * tp0 / np.maximum(1, den0)).mean(axis=-1)
        f1 = (2 * tp1 / np.maximum(1, den1)).mean(axis=-1)
        return f1 - f0

    rng = np.random.RandomState(42)
    n = len(truth)
    observed = float(difference(matrix.sum(axis=0)))
    samples = np.empty(draws)
    for start in range(0, draws, 128):
        n_batch = min(128, draws - start)
        idx = rng.randint(0, n, size=(n_batch, n))
        counts = np.stack([np.bincount(row, minlength=n) for row in idx])
        samples[start:start + n_batch] = difference(counts @ matrix)
    low, high = np.quantile(samples, [.025, .975])
    return dict(point_delta=observed, bootstrap_mean_delta=float(samples.mean()),
                ci_95_low=float(low), ci_95_high=float(high),
                p_two_sided_centered=float((1 + np.count_nonzero(np.abs(samples - observed) >= abs(observed)))
                                           / (draws + 1))), samples


def verify_canonical(packet, result_dir, audit):
    r1 = packet / "canonical"
    ensemble = r1 / "evaluation"
    require(audit["campaign_scope"] == "canonical_p02", "Expected six canonical P02 reruns")
    predictions, mixed_predictions, scores = [], [], {}
    array_count = 0
    for cell in ("C0", "C1"):
        base = result_dir / cell
        producer = ensemble / (cell + "_ensemble")
        y = np.load(base / "targets_test.npy", allow_pickle=False)
        val = np.load(base / "targets_val.npy", allow_pickle=False)
        for name in ("probs_val", "probs_test", "targets_val", "targets_test",
                     "val_sample_ids", "test_sample_ids", "thresholds"):
            p, q = (np.load(d / (name + ".npy"), allow_pickle=False) for d in (base, producer))
            same_format = p.dtype == q.dtype
            if name.startswith("targets_"):
                # The P02 exports use int8 targets. R3 writes identical binary values as uint8.
                same_format |= {p.dtype, q.dtype} == {np.dtype("int8"), np.dtype("uint8")}
            require(same_format and np.array_equal(p, q), f"R1 canonical {cell} {name} differs")
            array_count += 1
        threshold = np.load(base / "thresholds.npy", allow_pickle=False)
        probabilities = np.load(base / "probs_test.npy", allow_pickle=False)
        predictions.append((probabilities >= threshold).astype(np.int8))
        canonical = [r1 / "downloads" / f"R1V2-p02-rerun-20261127-{cell}-s{seed}" / "runs" / cell / f"seed_{seed}"
                     for seed in SEEDS]
        legacy = packet / "comparison_old_seed42" / (cell + "_seed42")
        for name in ("val_sample_ids", "test_sample_ids", "targets_val", "targets_test"):
            require(np.array_equal(np.load(legacy / (name + ".npy"), allow_pickle=False),
                                   np.load(canonical[0] / (name + ".npy"), allow_pickle=False)),
                    f"{cell} old and new seed 42 alignment differs")
        old_meta = rd(legacy / "metadata.json")
        new_audit = audit["runs"][f"{cell}/42"]
        require(old_meta["run_id"] == f"R1-{cell}-s42" and new_audit["run_id"] != old_meta["run_id"],
                f"{cell} old seed 42 identity not distinct")
        averages = {}
        for split in ("val", "test"):
            name = f"probs_{split}.npy"
            old_p = np.load(legacy / name, allow_pickle=False)
            new_p = np.load(canonical[0] / name, allow_pickle=False)
            require(not np.array_equal(old_p, new_p), f"{cell} {split}: seed-42 scores unexpectedly identical")
            averages[split] = np.mean(np.stack([old_p, *[np.load(d / name, allow_pickle=False)
                                                          for d in canonical[1:]]]), axis=0, dtype=np.float32)
        fitted = np.full(val.shape[1], .5, dtype=np.float32)
        grid = np.arange(.05, .95, .01)
        for label, truth in enumerate(val.T):
            if truth.sum() >= 10:
                calls = averages["val"][:, label, None] >= grid
                tp = (calls * truth[:, None]).sum(axis=0)
                f1 = 2 * tp / (calls.sum(axis=0) + truth.sum())
                fitted[label] = np.clip(grid[f1.argmax()], .15, .85)
        mixed_predictions.append((averages["test"] >= fitted).astype(np.int8))
        canonical_f1 = float(f1_score(y, predictions[-1], average="macro", zero_division=0))
        mixed_f1 = float(f1_score(y, mixed_predictions[-1], average="macro", zero_division=0))
        require(close(mixed_f1, rd(BASELINE / "four_cell_superseded_20261130/ensemble_metrics.json")[cell]["test"]["mf1_opt"]),
                f"{cell} old mixed-campaign publication cannot be reproduced")
        scores[cell] = dict(canonical_mf1=canonical_f1, superseded_mixed_mf1=mixed_f1,
                            old_seed42=old_meta["run_id"], new_seed42=new_audit["run_id"])
    r1_comparison, draws = randomstate_macro_f1(y.astype(np.int8), *predictions)
    r1_reference = rd(ensemble / "paired_C1_C0.json")
    require(all(close(r1_reference[k], v) for k, v in r1_comparison.items()), "R1 RandomState summary differs")
    saved_draws = np.load(ensemble / "bootstrap_macro_f1_deltas.npy", allow_pickle=False)
    require(np.array_equal(draws, saved_draws), "R1 RandomState draw array differs")
    mixed, _ = randomstate_macro_f1(y.astype(np.int8), *mixed_predictions)
    return dict(ensemble_arrays_exact=array_count, scores=scores, r1_randomstate_draws_exact=len(draws),
                r1_canonical_randomstate=r1_comparison, superseded_mixed_randomstate=mixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Output directory from r3_four_cell.py")
    parser.add_argument("--canonical-p02", type=Path, help="Also replay the source P02 and mixed seed-42 diagnosis")
    options = parser.parse_args()
    result_dir = options.output_dir / "evaluation"
    prior_hashes = rd(BASELINE / "run_provenance.json")["original_evaluator_output_sha256"]
    status = rd(result_dir / "evaluation_status.json")
    require(status["status"] == "COMPLETE" and status["exit_code"] == 0, "Evaluator did not complete")
    require(all(sha256((result_dir / path).read_bytes()).hexdigest() == digest
                for path, digest in status["files"].items()), "Output hash mismatch")
    manifest = rd(result_dir / "bootstrap_manifest.json")
    require(manifest["draws"] == 10000 and manifest["rng_seed"] == 42 and manifest["seeds"] == list(SEEDS)
            and manifest["family_complete"] and set(manifest["sources"]) == set(CELLS)
            and len({row["run_id"] for cell in CELLS for row in manifest["sources"][cell]}) == 12,
            "Wrong bootstrap manifest or run inventory")
    per_seed = rows(result_dir / "per_seed_results.csv")
    audit = rd(options.output_dir / "input_audit.json")
    require(audit["status"] == "PASS" and len(per_seed) == 12 and
            {(row["cell"], int(row["seed"])) for row in per_seed} == {(cell, seed) for cell in CELLS for seed in SEEDS},
            "Wrong per-seed inventory")
    for row in per_seed:
        checked = audit["runs"][f'{row["cell"]}/{row["seed"]}']
        require(row["run_id"] == checked["run_id"]
                and all(close(row[key], val) for key, val in checked["scores"]["test"].items()),
                "Per-seed table differs from independently bound run inputs")
    results = {}
    independently_checked = 0
    matched = {(row["cell"], row["metric"]): row for row in rows(result_dir / "matched_results.csv")}
    require(len(matched) == 16, "Wrong matched metric count")
    comparison_outputs = []
    test_reference = {}
    validate_reference = {}
    for cell in CELLS:
        base = result_dir / cell
        results[cell] = rd(base / "metrics.json")
        label_order = rd(base / "labels.json")
        thresholds = np.load(base / "thresholds.npy", allow_pickle=False)
        for split, reference in (("val", validate_reference), ("test", test_reference)):
            y = np.load(base / f"targets_{split}.npy", allow_pickle=False)
            ids = np.load(base / f"{split}_sample_ids.npy", allow_pickle=False)
            p = np.load(base / f"probs_{split}.npy", allow_pickle=False)
            if not reference:
                reference.update(labels=label_order, ids=ids, y=y)
            require(label_order == reference["labels"] and np.array_equal(ids, reference["ids"])
                    and np.array_equal(y, reference["y"]), f"Four-cell alignment failure: {split}")
            require(np.all(y.sum(axis=0) > 0), "Independent AP check expects positive labels")
            observed = {
                "mf1_opt": f1_score(y, p >= thresholds, average="macro", zero_division=0),
                "mf1_fix": f1_score(y, p >= .5, average="macro", zero_division=0),
                "micro_f1": f1_score(y, p >= thresholds, average="micro", zero_division=0),
                "map": average_precision_score(y, p, average="macro"),
            }
            require(all(close(value, results[cell][split][key]) for key, value in observed.items()),
                    f"{cell} {split}: sklearn metrics differ")
            independently_checked += len(observed)
            if split == "test":
                for key, value in observed.items():
                    subset = [float(row[key]) for row in per_seed if row["cell"] == cell]
                    summary = matched[cell, key]
                    require(close(np.mean(subset), summary["seed_mean"])
                            and close(np.std(subset, ddof=1), summary["seed_sample_sd"])
                            and close(value, summary["ensemble"]), f"{cell} {key}: wrong summary")
        if cell in {"F7", "F8"}:
            for name in sorted(path.name for path in base.iterdir()):
                key = f"{cell}/{name}"
                actual = (base / name).read_bytes()
                variants = [actual]
                if name.endswith(".json"):
                    lf = actual.replace(b"\r\n", b"\n")
                    variants.extend([lf, lf.replace(b"\n", b"\r\n")])
                require(prior_hashes[key] in {sha256(blob).hexdigest() for blob in variants},
                        f"Previous replay hash differs for {key}")
                comparison_outputs.append(key)
    archive = result_dir / "bootstrap_F8-F7.npy"
    require(sha256(archive.read_bytes()).hexdigest() == prior_hashes[archive.name], "F8-F7 prior draws differ")
    comparison_outputs.append(archive.name)
    paired = {(row["contrast"], row["metric"]): row for row in rows(result_dir / "paired_tests.csv")}
    require(set(paired) == {(pair, metric) for pair in FAMILIES for metric in PAIRED_METRICS}, "Wrong hypothesis family")
    independent_p = {}
    historic_paired = {row["metric"]: row for row in rows(BASELINE / "paired_tests.csv")}
    for pair in FAMILIES:
        candidate, reference = pair.split("-")
        draws = np.load(result_dir / f"bootstrap_{pair}.npy", allow_pickle=False)
        require(draws.shape == (10000, 2) and np.isfinite(draws).all(), f"Invalid {pair} draws")
        for index, metric in enumerate(PAIRED_METRICS):
            row = paired[pair, metric]
            observed = float(row["point_delta"])
            delta = results[candidate]["test"][metric] - results[reference]["test"][metric]
            a, b = np.quantile(draws[:, index], [.025, .975])
            raw = (1 + np.count_nonzero(np.abs(draws[:, index] - observed) >= abs(observed))) / 10001
            require(close(observed, delta) and close(row["bootstrap_mean"], draws[:, index].mean())
                    and close(row["ci_low"], a) and close(row["ci_high"], b) and close(row["p_raw"], raw),
                    f"Bootstrap summary differs for {pair} {metric}")
            independent_p[pair, metric] = raw
            if pair == "F8-F7":
                require(all(row[key] == value for key, value in historic_paired[metric].items() if key != "p_holm"),
                        f"Prior F8-F7 paired summary differs: {metric}")
    ordering = sorted(independent_p, key=independent_p.get)
    steps = [(4 - j) * independent_p[key] for j, key in enumerate(ordering)]
    corrected = {key: min(1.0, max(steps[:i + 1])) for i, key in enumerate(ordering)}
    require(all(close(paired[key]["p_holm"], p) for key, p in corrected.items()), "Holm ordering or values differ")
    result = {"status": "PASS", "files_with_verified_sha256": len(status["files"]), "runs": len(per_seed),
              "independent_sklearn_ensemble_metrics": independently_checked,
              "f8_f7_match_prior_replay_hashes": comparison_outputs, "f8_f7_raw_paired_rows_match": True,
              "holm_in_raw_p_order": [{"contrast": key[0], "metric": key[1], "p_raw": independent_p[key],
                                        "p_holm": corrected[key]} for key in ordering]}
    if options.canonical_p02:
        result["canonical_p02"] = verify_canonical(options.canonical_p02, result_dir, audit)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with (options.output_dir / "output_verification.json").open("x", encoding="utf-8") as handle:
        handle.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
