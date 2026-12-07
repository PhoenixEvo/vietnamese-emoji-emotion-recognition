"""Reconstruct and replay the four current R1 P04 Macro-F1 subgroup contrasts."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import emoji
import numpy as np
from sklearn.metrics import f1_score

from r3_verify_four_cell import close, randomstate_macro_f1, rd, require

ROOT = Path(__file__).resolve().parents[1]
P04_RERUN = "rerun_20261127"
P04_F = "F7_F8_received_20261130"
P04_OLD = "original_20261126"
GROUPS = ("emoji_present_unicode", "emoji_absent_unicode")
SCORES = ("baseline_macro_f1", "treatment_macro_f1", "delta", "ci_95_low", "ci_95_high", "p_raw")


def by_suffix(hashes, suffix):
    selected = [digest for name, digest in hashes.items() if name.endswith(suffix)]
    require(len(selected) == 1, f"Unknown or ambiguous P04 source entry: {suffix}")
    return selected[0]


def load_array(path, name):
    return np.load(path / (name + ".npy"), allow_pickle=False)


def inspect_f_archive(path, hashes, replay):
    archive_hash = sha256(path.read_bytes()).hexdigest()
    require(archive_hash == by_suffix(hashes, "EmoViS_R3_F7_F8_ensembles_R1_handoff.zip"),
            "R1 received a different F7/F8 handoff")
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("checksums.json"))
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == set(manifest) | {"checksums.json"}
                and archive.testzip() is None, "Unexpected F7/F8 ZIP inventory")
        require(all(sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest.items()),
                "F7/F8 ZIP member hash mismatch")
        labels = json.loads(archive.read("shared/labels.json"))
        for cell in ("F7", "F8"):
            base = replay / cell
            require(rd(base / "labels.json") == labels, "F7/F8 ZIP label order differs")
            for member, replay_name in [
                *[(f"{cell}/{name}.npy", name) for name in ("probs_val", "probs_test", "thresholds")],
                *[(f"shared/ids_{split}.npy", f"{split}_sample_ids") for split in ("val", "test")],
                *[(f"shared/targets_{split}.npy", f"targets_{split}") for split in ("val", "test")],
            ]:
                original = np.load(BytesIO(archive.read(member)), allow_pickle=False)
                require(np.array_equal(original, load_array(base, replay_name)),
                        f"{cell}: {member} differs from verified local run ensemble")
    return archive_hash, len(names)


def verify_p04(p04, p02, handoff, data, replay):
    source_file = p04 / "P04_results.json"
    precision_file = p04 / "P04_macro_f1_full_precision.csv"
    source = rd(source_file)
    hashes = source["input_sha256"]
    require((source["n_test"], source["n_labels"], source["iterations"]) == (2067, 28, 10000)
            and source["rng"].startswith("numpy.random.RandomState(42)")
            and "no subgroup refitting" in source["threshold_policy"], "Unexpected P04 protocol")
    expected_f = {(version, group) for version in (P04_RERUN, P04_F, P04_OLD) for group in GROUPS}
    rows = {(row["version"], row["group"]): row for row in source["results"]}
    require(len(rows) == len(source["results"]) == 6 and set(rows) == expected_f, "Unexpected P04 rows")
    with precision_file.open(encoding="utf-8-sig", newline="") as fp:
        csv_rows = list(csv.DictReader(fp))
    require(len(csv_rows) == 6 and all(
        all(str(rows[row["version"], row["group"]][key]) == row[key]
            for key in ("n", "baseline", "treatment"))
        and all(close(rows[row["version"], row["group"]][key], row[key]) for key in SCORES)
        for row in csv_rows), "P04 CSV differs from P04 JSON")
    source_bootstrap = p02 / "source/evaluate_campaign.py"
    require(sha256(source_bootstrap.read_bytes()).hexdigest() == by_suffix(hashes, "/evaluate_campaign.py"),
            "Pinned R1 bootstrap source differs")
    f_hash, members = inspect_f_archive(handoff, hashes, replay)
    ids = load_array(replay / "F7", "test_sample_ids")
    targets = load_array(replay / "F7", "targets_test").astype(np.int8)
    labels = rd(replay / "F7/labels.json")
    with data.open(encoding="utf-8-sig", newline="") as fp:
        corpus = list(csv.DictReader(fp))
    require([row["id"] for row in corpus] == ids.tolist(), "Test CSV order differs from ensemble IDs")
    require(targets.shape == (2067, 28) and len(labels) == 28
            and np.isin(targets, (0, 1)).all(), "Bad P04 targets or labels")
    require(emoji.__version__ == "2.15.0", "Use the pinned Unicode emoji detector (emoji==2.15.0)")
    present = np.asarray([bool(emoji.emoji_list(row["text"])) for row in corpus], dtype=np.bool_)
    masks = dict(zip(GROUPS, (present, ~present)))
    mask_hashes, support = {}, {}
    for group, mask in masks.items():
        buffer = BytesIO()
        np.save(buffer, mask, allow_pickle=False)
        mask_hash = sha256(buffer.getvalue()).hexdigest()
        require(mask_hash == by_suffix(hashes, f"/subgroups/{group}_mask.npy"),
                f"{group}: locally reconstructed NPY mask differs from R1 hash")
        mask_hashes[group] = mask_hash
        support[group] = dict(n=int(mask.sum()), label_positives=dict(zip(labels, targets[mask].sum(axis=0).tolist())))
    decisions = {}
    for cell in ("C0", "C1", "F7", "F8"):
        base = replay / cell
        require(rd(base / "labels.json") == labels
                and np.array_equal(load_array(base, "test_sample_ids"), ids)
                and np.array_equal(load_array(base, "targets_test"), targets),
                f"{cell}: mismatched sample or label order")
        if cell in {"C0", "C1"}:
            original = p02 / "canonical/evaluation" / (cell + "_ensemble")
            for name in ("targets_test", "test_sample_ids", "probs_test", "thresholds"):
                require(sha256((original / (name + ".npy")).read_bytes()).hexdigest()
                        == by_suffix(hashes, f"/p02_rerun_20261127/evaluation/{cell}_ensemble/{name}.npy")
                        and np.array_equal(load_array(original, name), load_array(base, name)),
                        f"{cell}: P04 data does not match the rebuilt P02 ensemble")
        probability = load_array(base, "probs_test")
        threshold = load_array(base, "thresholds")
        require(probability.shape == targets.shape and threshold.shape == (28,)
                and np.isfinite(probability).all() and np.isfinite(threshold).all()
                and np.all((0 <= probability) & (probability <= 1)), f"{cell}: invalid P04 predictions")
        decisions[cell] = (probability >= threshold).astype(np.int8)
    verified = []
    for version, baseline, treatment in ((P04_RERUN, "C0", "C1"), (P04_F, "F7", "F8")):
        for group, mask in masks.items():
            y, a, b = targets[mask], decisions[baseline][mask], decisions[treatment][mask]
            point_a = float(f1_score(y, a, average="macro", zero_division=0))
            point_b = float(f1_score(y, b, average="macro", zero_division=0))
            paired, _ = randomstate_macro_f1(y, a, b)
            observed = dict(version=version, group=group, n=len(y), baseline=baseline, treatment=treatment,
                            baseline_macro_f1=point_a, treatment_macro_f1=point_b, delta=paired["point_delta"],
                            ci_95_low=paired["ci_95_low"], ci_95_high=paired["ci_95_high"],
                            p_raw=paired["p_two_sided_centered"])
            expected = rows[version, group]
            require(all(observed[key] == expected[key] for key in ("n", "baseline", "treatment"))
                    and all(close(observed[key], expected[key]) for key in SCORES),
                    f"P04 numbers differ for {version} {group}")
            verified.append(observed)
    return dict(status="PASS", source_json_sha256=sha256(source_file.read_bytes()).hexdigest(),
                source_csv_sha256=sha256(precision_file.read_bytes()).hexdigest(), f7_f8_zip_sha256=f_hash,
                f7_f8_zip_members_checked=members, detector="emoji.emoji_list, emoji==2.15.0, raw Unicode",
                mask_sha256=mask_hashes, support=support, iterations=10000, rng="numpy.random.RandomState(42)",
                threshold_policy=source["threshold_policy"], p_policy=source["p_policy"],
                legacy_rows_status="November 26 rows excluded from canonical evaluation; source predictions absent here.",
                scope_limit="Original mask copies, row_masks.csv and per-draw R1 subgroup arrays absent from delivery. "
                            "Both locally rebuilt NPY masks match R1 hashes; points, CI and raw p are independently replayed.",
                results=verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p04", type=Path, required=True)
    parser.add_argument("--p02", type=Path, required=True)
    parser.add_argument("--r3-handoff", type=Path,
                        default=ROOT / "artifacts/reviewer03/R1_handoff/EmoViS_R3_F7_F8_ensembles_R1_handoff.zip")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "data/vigoemotions/test.csv")
    parser.add_argument("--replay", type=Path, required=True)
    options = parser.parse_args()
    result = verify_p04(options.p04, options.p02, options.r3_handoff, options.test_csv, options.replay / "evaluation")
    with (options.replay / "p04_verification.json").open("x", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()
