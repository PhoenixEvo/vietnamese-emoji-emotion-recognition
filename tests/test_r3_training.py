"""Offline tests for the R3 recipe, saved bundles, and paired evaluator."""
import copy
import csv
import hashlib
import json
import logging
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader
from transformers import BertConfig, BertModel, BertTokenizer

from scripts import r3_evaluate as evaluate
from scripts import r3_train
from src import r3_training as train


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT.parent / "Reviewer03_C0_C1_seed42_20261127"
COMMIT = "8cab79a1d673aa075c9d575180a3192e4c5705da"


def read_config(cell):
    path = ROOT / f"configs/canonical/{cell.lower()}_r3_matched.yaml"
    return path, yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _fallback_contract():
    c0 = yaml.safe_load((ROOT / "configs/canonical/c0_text_wbce.yaml").read_text(encoding="utf-8"))
    c1 = yaml.safe_load((ROOT / "configs/canonical/c1_emoji2vec_wbce.yaml").read_text(encoding="utf-8"))
    docs_files = ("label_dict.json", "patterns.json", "emojis.json", "teencode4.txt")
    bundle_files = {
        f"docs/{name}": train.file_hash(ROOT / "docs" / name) for name in docs_files
    }
    bundle_files["emoji2vec.bin"] = train.file_hash(ROOT / "data/emoji2vec.bin")
    bundle_files["run_decisive_ablations.py"] = train.lf_hash(ROOT / "scripts/run_decisive_ablations.py")
    return {
        "model_revision": train.MODEL_REVISION,
        "label_order": json.loads((ROOT / "docs/label_dict.json").read_text(encoding="utf-8")),
        "runtime": {
            "gpus": ["Tesla T4", "Tesla T4"],
            "packages": ["torch", "transformers", "numpy", "emoji"],
        },
        "bundle_files": bundle_files,
        "configs": {"C0": c0, "C1": c1},
        "data": {},
    }


def build_fixture(path):
    contract_path = PACKET / "shared_contract.json"
    ref = load_json(contract_path) if contract_path.is_file() else _fallback_contract()
    model_dir, docs, data, packet = (path / name for name in ("model", "docs", "data", "packet"))
    for folder in (model_dir, docs, data, packet):
        folder.mkdir(parents=True)
    for dst in (docs / name for name in ("label_dict.json", "patterns.json", "emojis.json", "teencode4.txt")):
        raw = (ROOT / "docs" / dst.name).read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        expected = ref["bundle_files"][f"docs/{dst.name}"]
        dst.write_bytes(next(b for b in (raw, lf, lf.replace(b"\n", b"\r\n"))
                             if hashlib.sha256(b).hexdigest() == expected))
    vocab = model_dir / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntext\nemoji\nanother\n", encoding="utf-8")
    BertTokenizer(str(vocab)).save_pretrained(model_dir)
    torch.manual_seed(10)
    model = BertModel(BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                                 intermediate_size=12, max_position_embeddings=170))
    model.save_pretrained(model_dir)
    ref["model_files"] = {f.name: train.file_hash(f) for f in model_dir.iterdir()}
    for split in train.SPLITS:
        ids = [f"{split}-{i:02d}" for i in range(12)]
        targets = np.asarray([[(i // 2 + c) % 3 == 0 for c in range(28)] for i in range(12)], dtype=np.uint8)
        file = data / f"{split}.csv"
        with file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["id", "text", "labels"])
            for i, (sample_id, row) in enumerate(zip(ids, targets)):
                writer.writerow([sample_id, "text 😊" if i % 2 else "another text", np.flatnonzero(row).tolist()])
        ref["data"][split] = dict(csv_sha256=train.file_hash(file), ids_sha256=train.id_digest(ids),
                                  targets_sha256=hashlib.sha256(targets.tobytes()).hexdigest(), rows=len(ids))
    labels = list(train.r1.EMOTION_LABELS)
    reference_hash = train.digest(ref)
    write_json(packet / "shared_contract.json", ref)
    write_json(packet / "label_order.json", labels)
    write_json(packet / "pair_manifest.json", {"common_protocol": {"contract_sha256": reference_hash, "label_order": labels}})
    return packet, data, docs, model_dir, reference_hash


class RecipeTests(unittest.TestCase):
    def test_strict_profile_and_r1_config_parity(self):
        f7, f8 = (read_config(cell)[1] for cell in ("F7", "F8"))
        contract_path = PACKET / "shared_contract.json"
        if contract_path.is_file():
            ref = load_json(contract_path)
            details = load_json(PACKET / "pair_manifest.json")["common_protocol"]["training"]
        else:
            ref = _fallback_contract()
            details = {"num_workers": 2, "gradient_accumulation_steps": 1}
        for cell, r1_cell, config in (("F7", "C0", f7), ("F8", "C1", f8)):
            self.assertEqual(train.validate_recipe(config, 42, f"R3-{cell}-S42-A01"), cell)
            r1 = ref["configs"][r1_cell]
            for section in ("preprocessing", "thresholds"):
                self.assertEqual(config[section], r1[section])
            for k, v in r1["training"].items():
                self.assertEqual(config["training"][k], v)
            for k, v in r1["model"].items():
                self.assertEqual(config["model"][k], v)
            self.assertEqual(config["model"]["revision"], ref["model_revision"])
            for k in ("num_workers", "gradient_accumulation_steps"):
                self.assertEqual(config["training"][k], details[k])
            for section, key, value in (("model", "use_emoji_branch", not config["model"]["use_emoji_branch"]),
                                        ("loss", "use_cb_reweighting", False), ("training", "devices_per_process", 2),
                                        ("thresholds", "source_split", "test"), ("training", "ignored", 1)):
                modified = copy.deepcopy(config)
                modified[section][key] = value
                with self.assertRaises(ValueError):
                    train.validate_recipe(modified, 42, f"R3-{cell}-S42-A01")
        for section in ("preprocessing", "loss", "training", "thresholds"):
            self.assertEqual(f7[section], f8[section])
        self.assertEqual({k for k in f7["model"] if f7["model"][k] != f8["model"][k]},
                         {"use_emoji_branch", "projection_order"})

    def test_loss_value_gradient_and_negative_only_for_both_cells(self):
        counts = np.arange(1, 29)
        training_targets = (np.arange(28)[:, None] < counts[None, :]).astype(np.uint8)
        weight = .001 / (1 - .999 ** counts)
        weight /= weight.mean()
        inputs = np.tile(np.array([-5., -1.5, .3, 2.], dtype=np.float64), 7)[None, :].repeat(2, axis=0)
        y = np.stack([np.arange(28) % 3 == 0, np.zeros(28, dtype=bool)])
        p = 1 / (1 + np.exp(-inputs))
        q = np.maximum(0, p - .05)
        ref_loss = (-y.astype(float) * weight * np.log(p) - (~y) * (q**4 * np.log1p(-q))).mean()
        neg_slope = -4 * q**3 * np.log1p(-q) + q**4 / (1 - q)
        ref_grad = (y * weight * (p - 1) + (~y) * neg_slope * p * (1 - p)) / y.size
        for cell in ("F7", "F8"):
            criterion = train.make_objective(training_targets, read_config(cell)[1]["loss"])
            logits = torch.tensor(inputs, requires_grad=True)
            labels = torch.from_numpy(y.astype(np.float64))
            actual = criterion(logits, labels)
            actual.backward()
            self.assertAlmostEqual(float(actual.detach()), ref_loss, places=8)
            np.testing.assert_allclose(logits.grad.numpy(), ref_grad, rtol=1e-6, atol=1e-10)
            no_cb = train.AsymmetricLoss(gamma_negative=4, gamma_positive=0, probability_clip=.05)
            torch.testing.assert_close(criterion(logits[1:], labels[1:]), no_cb(logits[1:], labels[1:]))
            self.assertAlmostEqual(float(criterion.positive_class_weights.mean()), 1., places=6)

    def test_no_emoji_and_oov_pooling_in_r1_head_path(self):
        dataset = train.r1.AblationDataset.__new__(train.r1.AblationDataset)
        dataset.emoji_dim = 300
        dataset.e2v = {"😊": np.ones(300, dtype=np.float32)}
        self.assertEqual(train.r1.extract_emojis("text 😊😀"), ["😊", "😀"])
        np.testing.assert_array_equal(dataset._get_emoji_vector(["😊", "😀"]), np.full(300, 0.5))
        np.testing.assert_array_equal(dataset._get_emoji_vector([]), np.zeros(300))
        sequence = torch.tensor([[[1., 2.], [9., 8.], [100., 100.]]])
        torch.testing.assert_close(train.r1.MaskedMeanPooling()(sequence, torch.tensor([[1, 1, 0]])),
                                   torch.tensor([[5., 5.]]))


class EpochModel(torch.nn.Module):
    """Programmed validation curve while the optimizer updates an actual parameter."""
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("epoch", torch.zeros((), dtype=torch.int64))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.epoch.add_(1)
        return self

    def forward(self, input_ids, attention_mask):
        logits = (torch.where(self.epoch < 3, 3 - self.epoch, -1).float() + self.offset).expand(len(input_ids), 28)
        return logits, logits


class FitTests(unittest.TestCase):
    def test_earliest_tie_wins_and_both_splits_come_from_reloaded_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = {s: [dict(input_ids=torch.tensor([1]), attention_mask=torch.tensor([1]),
                             labels=torch.ones(28), sample_id=f"{s}-0")] for s in train.SPLITS}
            loaders = {s: DataLoader(items, batch_size=1) for s, items in rows.items()}
            expected = {s: ([f"{s}-0"], np.ones((1, 28), dtype=np.uint8)) for s in ("val", "test")}
            settings = dict(read_config("F7")[1]["training"], early_stopping_patience=2)
            logger = logging.getLogger("r3.test.programmed_epoch")
            logging.getLogger().setLevel(logging.WARNING)
            model = EpochModel()
            criterion = train.make_objective(np.ones((2, 28)), read_config("F7")[1]["loss"])
            metrics = train.fit_export(model, loaders, expected, criterion, settings, 42, "F7", out,
                                       torch.device("cpu"), logger)
            with (out / "training_history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual([row["decision"] for row in history], ["best", "continue", "early_stop"])
            self.assertEqual([float(row["val_mf1_fixed_0_5"]) for row in history], [1., 1., 0.])
            self.assertEqual(metrics["best_epoch"], 1)
            self.assertEqual(int(model.epoch), 1)
            independent = EpochModel()
            checkpoint = torch.load(out / "best_checkpoint.pt", map_location="cpu", weights_only=True)
            independent.load_state_dict(checkpoint["model_state_dict"], strict=True)
            for split in ("val", "test"):
                logits, _ = independent(torch.tensor([[1]]), torch.tensor([[1]]))
                np.testing.assert_array_equal(np.load(out / f"probs_{split}.npy"), logits.sigmoid().detach().numpy())
                self.assertGreater(float(logits[0, 0].detach()), 1.5)


class PipelineTests(unittest.TestCase):
    def test_cpu_train_export_validate_and_evaluate_both_cells_and_all_seeds(self):
        evidence_dir = os.environ.get("R3_FIXTURE_OUTPUT")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fixture"
            packet, csv_dir, docs, model_dir, ref = build_fixture(out)
            bundles = {}
            real_loader = train.DataLoader
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                # Keep the production two-worker recipe and avoid Windows worker launch overhead for tiny fixtures.
                def single_worker_fixture(*args, **kwargs):
                    self.assertEqual(kwargs["num_workers"], 2)
                    return real_loader(*args, **dict(kwargs, num_workers=0))
                with patch.object(train, "REFERENCE_HASH", ref), patch.object(evaluate, "REFERENCE_SHA", ref), \
                     patch.object(train, "DataLoader", side_effect=single_worker_fixture):
                    for cell in ("F7", "F8"):
                        config_path, _ = read_config(cell)
                        bundles[cell] = []
                        for seed in (42, 1, 7):
                            run_id = f"R3-{cell}-S{seed}-A01"
                            bundle = out / run_id
                            argv = ["--config", str(config_path), "--data-dir", str(csv_dir), "--docs-dir", str(docs),
                                    "--model-dir", str(model_dir), "--emoji2vec-path", str(ROOT / "data/emoji2vec.bin"),
                                    "--reference-contract", str(packet / "shared_contract.json"), "--output-dir", str(bundle),
                                    "--seed", str(seed), "--run-id", run_id, "--source-commit", COMMIT, "--device", "cpu"]
                            r3_train.main(argv)
                            self.assertEqual(load_json(bundle / "metadata.json")["status"], "CPU_DIAGNOSTIC")
                            self.assertIn("epoch=", (bundle / "train.log").read_text())
                            bundles[cell].append(str(bundle))
                    target = out / "evaluation"
                    evaluate.main(["--reference-packet", str(packet), "--data-dir", str(csv_dir), "--cell", "F7", *bundles["F7"],
                                   "--cell", "F8", *bundles["F8"], "--output-dir", str(target), "--diagnostic", "--draws", "70"])
                    self.assertEqual(load_json(target / "evaluation_status.json")["status"], "CPU_DIAGNOSTIC")
                    self.assertEqual(np.load(target / "bootstrap_F8-F7.npy").shape, (70, 2))
                    self.assertFalse(load_json(target / "bootstrap_manifest.json")["family_complete"])
                    data = evaluate.load_canonical(packet, csv_dir)
                    with self.assertRaisesRegex(ValueError, "Incomplete"):
                        evaluate.load_run(Path(bundles["F7"][0]), "F7", data)
                    example = Path(bundles["F7"][0])
                    verified = evaluate.load_run(example, "F7", data, diagnostic=True)
                    with self.assertRaisesRegex(ValueError, "one run for each seed"):
                        evaluate.make_ensemble([verified, verified, verified], data)
                    for filename, mutate, error in (
                        ("test_sample_ids.npy", lambda x: x[np.r_[1, 0, 2:len(x)]], "IDs/targets"),
                        ("thresholds.npy", lambda x: np.full_like(x, .15), "Unverified validation thresholds"),
                        ("probs_test.npy", lambda x: np.full_like(x, np.nan), "Invalid test probabilities"),
                        ("labels.json", lambda x: x[::-1], "Incorrect label order"),
                    ):
                        changed = out / (Path(filename).stem + "-invalid")
                        shutil.copytree(example, changed)
                        file = changed / filename
                        if file.suffix == ".npy":
                            np.save(file, mutate(np.load(file)))
                        else:
                            write_json(file, mutate(load_json(file)))
                        checksums = load_json(changed / "checksums.json")
                        checksums[filename] = train.file_hash(file)
                        write_json(changed / "checksums.json", checksums)
                        with self.assertRaisesRegex(ValueError, error):
                            evaluate.load_run(changed, "F7", data, diagnostic=True)
                    with self.assertRaises(FileExistsError):
                        r3_train.main(argv)
                    val_mean = np.mean([np.load(Path(p) / "probs_val.npy") for p in bundles["F7"]], axis=0)
                    np.testing.assert_array_equal(np.load(target / "F7/thresholds.npy"),
                                                  evaluate.fit_validation(val_mean, data.targets["val"]))
            finally:
                torch.set_num_threads(previous_threads)
            if evidence_dir:
                destination = Path(evidence_dir)
                destination.mkdir(parents=True, exist_ok=False)
                shutil.copytree(out / "evaluation", destination / "evaluation")
                for cell in ("F7", "F8"):
                    for bundle in bundles[cell]:
                        path = Path(bundle)
                        shutil.copytree(path, destination / path.name)


class StatisticsTests(unittest.TestCase):
    def test_paired_common_draws_match_sklearn_with_ties_and_absent_classes(self):
        y = np.zeros((7, 28), dtype=np.uint8)
        y[[0, 1, 4], 0] = 1
        y[[1, 5], 1] = 1
        a = np.zeros_like(y, dtype=np.float32)
        a[:, 0] = [.1, .2, .9, .5, .2, .6, .7]
        b = a.copy()
        b[:, :2] = y[:, :2] * .8
        threshold = np.full(28, .5, dtype=np.float32)
        rows, result = evaluate.paired_bootstrap((a, threshold), (b, threshold), y, 41, 42)

        def direct(p, sample):
            yp, pp = y[sample], p[sample]
            ap = np.mean([average_precision_score(yp[:, c], pp[:, c]) if yp[:, c].any() else 0. for c in range(28)])
            return np.asarray([f1_score(yp, pp >= threshold, average="macro", zero_division=0), ap])

        rng = np.random.default_rng(42)
        verification = []
        for sample in rng.integers(len(y), size=(41, len(y))):
            verification.append(direct(b, sample) - direct(a, sample))
        np.testing.assert_allclose(result, verification, atol=1e-12, rtol=0)
        self.assertTrue(all(row["point_delta"] > 0 for row in rows))
        identical, distances = evaluate.paired_bootstrap((a, threshold), (a, threshold), y, 41, 42)
        self.assertTrue(all(row["p_raw"] == 1 and row["point_delta"] == 0 for row in identical))
        np.testing.assert_array_equal(distances, np.zeros((41, 2)))
        family = [dict(p_raw=p, p_holm=None) for p in (0.04, 0.01, 0.02, 0.5)]
        evaluate.holm(family)
        np.testing.assert_allclose([row["p_holm"] for row in family], [.08, .04, .06, .5])

    def test_exact_r1_thresholds_including_grid_boundary_and_small_support(self):
        targets = np.zeros((24, 28), dtype=np.uint8)
        targets[:12, 0] = 1
        targets[0, 1] = 1
        probs = np.full((24, 28), np.float32(.2), dtype=np.float32)
        probs[:12, 0] = np.float32(.6)
        np.testing.assert_array_equal(evaluate.fit_validation(probs, targets),
                                      train.r1.optimize_per_class_thresholds(probs, targets))


if __name__ == "__main__":
    unittest.main()
