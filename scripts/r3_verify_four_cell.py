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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Output directory from r3_four_cell.py")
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
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with (options.output_dir / "output_verification.json").open("x", encoding="utf-8") as handle:
        handle.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
