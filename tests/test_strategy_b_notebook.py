"""Synthetic scientific checks and static notebook checks. No model evaluation."""
import ast
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
import zipfile

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("strategy_b_campaign", REPO / "scripts/strategy_b_campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class ScientificChecks(unittest.TestCase):
    def test_hand_calculated_macro_all_28_labels(self):
        y = np.zeros((3, 28), dtype=np.int8)
        p = np.zeros_like(y)
        y[0, 0] = y[1, 1] = 1
        p[0, 0] = p[2, 0] = p[1, 1] = p[2, 1] = 1
        self.assertAlmostEqual(campaign.macro_f1(y, p), (2 / 3 + 2 / 3) / 28)
        self.assertEqual(campaign.macro_f1(np.zeros_like(y), np.zeros_like(y)), 0)

    def test_identical_system_bootstrap_is_zero_not_significant(self):
        rng = np.random.default_rng(5)
        y = rng.integers(0, 2, (20, 28), dtype=np.int8)
        p = rng.integers(0, 2, (20, 28), dtype=np.int8)
        result, draws = campaign.paired_bootstrap(y, p, p, iterations=100, seed=42)
        np.testing.assert_array_equal(draws, np.zeros(100))
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["ci95_low"], 0)
        self.assertEqual(result["ci95_high"], 0)
        self.assertEqual(result["p_two_sided_centered_bootstrap"], 1)

    def test_paired_difference_sign_and_reproducibility(self):
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, (30, 28), dtype=np.int8)
        baseline = np.zeros_like(y)
        treatment = y.copy()
        positive, draws_positive = campaign.paired_bootstrap(y, baseline, treatment, 100, 42)
        negative, draws_negative = campaign.paired_bootstrap(y, treatment, baseline, 100, 42)
        self.assertGreater(positive["delta"], 0)
        self.assertLess(negative["delta"], 0)
        np.testing.assert_array_equal(draws_positive, -draws_negative)
        self.assertEqual(positive["p_two_sided_centered_bootstrap"], negative["p_two_sided_centered_bootstrap"])
        repeated, draws_repeat = campaign.paired_bootstrap(y, baseline, treatment, 100, 42)
        self.assertEqual(repeated, positive)
        np.testing.assert_array_equal(draws_repeat, draws_positive)

    def test_holm_four_comparison_family(self):
        raw = [0.01, 0.04, 0.03, 0.20]
        np.testing.assert_allclose(campaign.holm(raw), [0.04, 0.09, 0.09, 0.20])
        np.testing.assert_array_equal(campaign.holm([1, 1, 1, 1]), [1, 1, 1, 1])

    def test_probability_validation_rejects_invalid_arrays(self):
        y = np.zeros((2, 28), dtype=np.int8)
        campaign.validate_arrays(np.zeros((2, 28)), y)
        for bad in (np.full((2, 28), np.nan), np.full((2, 28), 1.1), np.zeros((1, 28))):
            with self.assertRaises(ValueError):
                campaign.validate_arrays(bad, y)

    def test_training_go_and_budget_gates_before_work(self):
        ctx = {"contract_sha256": "reviewed", "reference_verified": True}
        with self.assertRaisesRegex(RuntimeError, "Training disabled"):
            campaign.train_session(ctx, [42], "", "", 100, 100, True)
        with self.assertRaisesRegex(RuntimeError, "Training disabled"):
            campaign.train_session(ctx, [42], "GO", "wrong", 100, 100, True)
        with self.assertRaises(ValueError):
            campaign.train_session(ctx, [99], "GO", "reviewed", 100, 100, True)
        with self.assertRaisesRegex(RuntimeError, "quota"):
            campaign.train_session(ctx, [42], "GO", "reviewed", None, 100, True)
        with self.assertRaisesRegex(RuntimeError, "session limit"):
            campaign.train_session(ctx, [42], "GO", "reviewed", 100, 6, True)


class NotebookChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads((REPO / "notebooks/EmoViS_Strategy_B_T4x2.ipynb").read_text(encoding="utf-8"))

    def test_all_cells_valid_unexecuted_python(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(len({x["id"] for x in self.notebook["cells"]}), len(self.notebook["cells"]))
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse(cell["source"])
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_default_cannot_train(self):
        config = next(c for c in self.notebook["cells"] if c["cell_type"] == "code")
        values = {}
        for node in ast.parse(config["source"]).body:
            if isinstance(node, ast.Assign):
                values[node.targets[0].id] = ast.literal_eval(node.value)
        self.assertEqual(values["MODE"], "preflight")
        self.assertEqual(values["GO_TOKEN"], "")
        self.assertEqual(values["APPROVED_CONTRACT_SHA256"], "")
        self.assertFalse(values["OWNER_CONFIRMS_OFFICIAL_INPUTS"])
        self.assertEqual(values["SESSION_SEEDS"], [42])

    def test_embedded_bundle_hashes_match_actual_sources(self):
        bootstrap = next(c["source"] for c in self.notebook["cells"] if c["cell_type"] == "code" and "PAYLOAD_B85 =" in c["source"])
        values = {}
        for node in ast.parse(bootstrap).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"PAYLOAD_B85", "PAYLOAD_SHA256"}:
                values[node.targets[0].id] = ast.literal_eval(node.value)
        payload = base64.b85decode(values["PAYLOAD_B85"])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), values["PAYLOAD_SHA256"])
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            manifest = json.loads(archive.read("payload_manifest.json"))
            for name, expected in manifest.items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)
                self.assertNotIn("..", Path(name).parts)
                if name.endswith(".py"):
                    ast.parse(archive.read(name))
            for member, path in (
                ("strategy_b_legacy.py", "scripts/run_decisive_ablations.py"),
                ("strategy_b_campaign.py", "scripts/strategy_b_campaign.py"),
            ):
                with self.subTest(member=member):
                    # Git may materialize Python sources with CRLF on Windows.
                    embedded = archive.read(member).replace(b"\r\n", b"\n")
                    checkout = (REPO / path).read_bytes().replace(b"\r\n", b"\n")
                    self.assertEqual(embedded, checkout)
            self.assertEqual(archive.read("emoji2vec.bin"), (REPO / "data/emoji2vec.bin").read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
