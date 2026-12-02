#!/usr/bin/env python3
"""CPU-only reproducibility and integrity tests for the EmoViS repository.

Runs without torch, transformers, sklearn, or GPU dependencies so reviewers and
automated CI can verify dataset checksums, artifact alignment, validation-only
thresholding, pure-Python checkpoint headers, exact metrics, statistical tests,
CLI overwrite guards, and provenance registry integrity in seconds.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import emovis_cli as cli  # noqa: E402


EXPECTED_LF_SHA256 = {
    "train.csv": "9abcb2b7d9fadd9da043a3af43e8ee569f7099d87d20daf39a69e7e1a76c5624",
    "val.csv": "d3a473a65bf10d3d07423306a4324e94c9979d42d58f6a05cceb4cc1cc4fcab0",
    "test.csv": "0f5fab6cbb2d02545d074dbd01bb6e3f24b2007ea9f3192305a029b5e17f654a",
}

EXPECTED_SPLIT_STATS = {
    "train.csv": (16531, 31545),
    "val.csv": (2066, 3958),
    "test.csv": (2067, 3942),
}

VERIFIED_4A_ENSEMBLES = {
    "4a_A0_baseline_cls_wbce": (0.628027, 0.624193, 0.670846),
    "4a_A1_text_cls_asl": (0.628802, 0.599476, 0.681764),
    "4a_A2_emovis_mean_asl": (0.635711, 0.608981, 0.687371),
    "4a_A3_emovis_mean_asl_cb": (0.636837, 0.610466, 0.687507),
}


class TestDataAndLabelIntegrity(unittest.TestCase):
    def test_vigoemotions_lf_hashes_counts_and_disjoint_ids(self) -> None:
        data_dir = REPO_ROOT / "data" / "vigoemotions"
        seen_ids: dict[str, set[str]] = {}
        for filename, expected_hash in EXPECTED_LF_SHA256.items():
            path = data_dir / filename
            self.assertTrue(path.is_file(), f"Missing split file: {path}")
            normalized = path.read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(cli.sha256_bytes(normalized), expected_hash, f"Checksum mismatch for {filename}")

            df, targets, label_lists = cli.load_raw_split(path)
            expected_rows, expected_positives = EXPECTED_SPLIT_STATS[filename]
            self.assertEqual(len(df), expected_rows)
            self.assertEqual(targets.shape, (expected_rows, 28))
            self.assertEqual(int(targets.sum()), expected_positives)
            self.assertEqual(df["id"].nunique(), expected_rows)
            for row_idx, raw_labels in enumerate(label_lists):
                self.assertEqual(
                    len(raw_labels),
                    len(set(raw_labels)),
                    f"Duplicate label ID found in {filename} row {row_idx}: {raw_labels}",
                )
            seen_ids[filename] = set(df["id"].tolist())

        self.assertEqual(len(seen_ids["train.csv"] & seen_ids["val.csv"]), 0)
        self.assertEqual(len(seen_ids["train.csv"] & seen_ids["test.csv"]), 0)
        self.assertEqual(len(seen_ids["val.csv"] & seen_ids["test.csv"]), 0)

    def test_label_dictionary_and_emoji2vec_header(self) -> None:
        label_dict_path = REPO_ROOT / "docs" / "label_dict.json"
        label_dict = json.loads(label_dict_path.read_text(encoding="utf-8"))
        self.assertEqual(len(label_dict), 28)
        for idx, name in enumerate(cli.EMOTION_LABELS):
            self.assertEqual(label_dict[str(idx)], name)

        e2v_path = REPO_ROOT / "data" / "emoji2vec.bin"
        self.assertTrue(e2v_path.is_file(), "Missing data/emoji2vec.bin")
        vocab, n_words, dim = cli.load_emoji2vec_vocab(e2v_path)
        self.assertEqual(n_words, 1661)
        self.assertEqual(dim, 300)
        self.assertEqual(len(vocab), 1661)


class TestArtifactAndThresholdConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.val_df, cls.val_ref_y, _ = cli.load_raw_split(REPO_ROOT / "data" / "vigoemotions" / "val.csv")
        cls.test_df, cls.test_ref_y, _ = cli.load_raw_split(REPO_ROOT / "data" / "vigoemotions" / "test.csv")
        cls.val_ids = cls.val_df["id"].tolist()
        cls.test_ids = cls.test_df["id"].tolist()

    def _assert_bundle_aligned(self, bundle_dir: Path, require_ids: bool = True) -> None:
        vp = np.load(bundle_dir / "val_probs.npy", allow_pickle=False)
        vy = np.load(bundle_dir / "val_targets.npy", allow_pickle=False)
        tp = np.load(bundle_dir / "test_probs.npy", allow_pickle=False)
        ty = np.load(bundle_dir / "test_targets.npy", allow_pickle=False)
        cli.validate_prob_target_arrays(vp, vy, expected_rows=2066)
        cli.validate_prob_target_arrays(tp, ty, expected_rows=2067)
        self.assertTrue(np.array_equal(vy, self.val_ref_y), f"val_targets mismatch in {bundle_dir}")
        self.assertTrue(np.array_equal(ty, self.test_ref_y), f"test_targets mismatch in {bundle_dir}")

        val_id_file = bundle_dir / "val_ids.json"
        test_id_file = bundle_dir / "test_ids.json"
        if require_ids or val_id_file.is_file():
            self.assertTrue(val_id_file.is_file(), f"Missing val_ids.json in {bundle_dir}")
            self.assertEqual(list(map(str, json.loads(val_id_file.read_text(encoding="utf-8")))), self.val_ids)
        if require_ids or test_id_file.is_file():
            self.assertTrue(test_id_file.is_file(), f"Missing test_ids.json in {bundle_dir}")
            self.assertEqual(list(map(str, json.loads(test_id_file.read_text(encoding="utf-8")))), self.test_ids)

    def test_verified_4a_and_historical_c3_bundles_aligned(self) -> None:
        for exp_name in VERIFIED_4A_ENSEMBLES:
            for sub in ("seed_42", "seed_1", "seed_7", "ensemble"):
                self._assert_bundle_aligned(REPO_ROOT / "artifacts" / "verified" / exp_name / sub, require_ids=True)

        hist_root = REPO_ROOT / "artifacts" / "historical" / "c3_historical_ensemble_06329"
        for sub in ("seed42", "seed1", "seed7", "ensemble"):
            self._assert_bundle_aligned(hist_root / sub, require_ids=False)

    def test_validation_only_threshold_guard_and_exact_refit(self) -> None:
        hist_ens = REPO_ROOT / "artifacts" / "historical" / "c3_historical_ensemble_06329" / "ensemble"
        vp = np.load(hist_ens / "val_probs.npy", allow_pickle=False)
        vy = np.load(hist_ens / "val_targets.npy", allow_pickle=False)
        with self.assertRaises(ValueError):
            cli.fit_per_class_thresholds_val_only(vp, vy, source_split="test")

        refit = cli.fit_per_class_thresholds_val_only(vp, vy, source_split="validation")
        saved, _ = cli.load_thresholds_any(hist_ens)
        self.assertLessEqual(float(np.max(np.abs(refit - saved))), 1e-9)
        self.assertTrue(np.all((saved >= 0.15) & (saved <= 0.85)))

        a3_seed42 = REPO_ROOT / "artifacts" / "verified" / "4a_A3_emovis_mean_asl_cb" / "seed_42"
        a3_vp = np.load(a3_seed42 / "val_probs.npy", allow_pickle=False)
        a3_vy = np.load(a3_seed42 / "val_targets.npy", allow_pickle=False)
        a3_refit = cli.fit_per_class_thresholds_val_only(a3_vp, a3_vy, source_split="validation")
        a3_saved, _ = cli.load_thresholds_any(a3_seed42)
        self.assertLessEqual(float(np.max(np.abs(a3_refit - a3_saved))), 1e-9)

    def test_checkpoint_headers_and_canonical_configs(self) -> None:
        a0_ckpt = REPO_ROOT / "artifacts" / "verified" / "4a_A0_baseline_cls_wbce" / "seed_42" / "best_checkpoint.pt"
        if a0_ckpt.is_file():
            a0_meta = cli.inspect_checkpoint(a0_ckpt)
            self.assertEqual(a0_meta["projection_layer_order"], "none")
            self.assertEqual(a0_meta["detected_architecture"], "TextViSoBERT (Baseline / MeanPooledText)")

        for seed in (42, 1, 7):
            a3_ckpt = REPO_ROOT / "artifacts" / "verified" / "4a_A3_emovis_mean_asl_cb" / f"seed_{seed}" / "best_checkpoint.pt"
            if a3_ckpt.is_file():
                meta = cli.inspect_checkpoint(a3_ckpt)
                self.assertEqual(meta["detected_architecture"], "CleanEmojiViSoBERT (4A)")
                self.assertEqual(meta["projection_layer_order"], "linear_layernorm_gelu")
                self.assertEqual(meta["head_keys_and_shapes"].get("emoji_projection.1.weight"), [768])

        cfg_dir = REPO_ROOT / "configs" / "canonical"
        cfg_files = sorted(cfg_dir.glob("*.yaml"))
        self.assertEqual(
            {path.name for path in cfg_files},
            {
                "4a_a3_emovis_asl_cb_historical.yaml",
                "b_a3_emovis_asl_cb.yaml",
                "c0_text_wbce.yaml",
                "c1_emoji2vec_wbce.yaml",
                "c2_raw_unicode_wbce.yaml",
                "f7_r3_matched.yaml",
                "f8_r3_matched.yaml",
            },
        )
        for cfg_path in cfg_files:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertIn("experiment_id", cfg)
            self.assertEqual(cfg["thresholds"]["source_split"], "validation")
            if cfg_path.name == "4a_a3_emovis_asl_cb_historical.yaml":
                self.assertEqual(cfg["model"]["projection_order"], "linear_layernorm_gelu")
            elif cfg_path.name in ("c1_emoji2vec_wbce.yaml", "b_a3_emovis_asl_cb.yaml", "f8_r3_matched.yaml"):
                self.assertEqual(cfg["model"]["projection_order"], "linear_gelu_layernorm")
            elif cfg_path.name == "f7_r3_matched.yaml":
                self.assertEqual(cfg["model"]["projection_order"], "none")


class TestMetricAndStatisticalReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.val_ref_y, _ = cli.load_raw_split(REPO_ROOT / "data" / "vigoemotions" / "val.csv")
        _, cls.test_ref_y, _ = cli.load_raw_split(REPO_ROOT / "data" / "vigoemotions" / "test.csv")

    def test_historical_c3_exact_metrics(self) -> None:
        hist_ens = REPO_ROOT / "artifacts" / "historical" / "c3_historical_ensemble_06329" / "ensemble"
        vp = np.load(hist_ens / "val_probs.npy", allow_pickle=False)
        tp = np.load(hist_ens / "test_probs.npy", allow_pickle=False)
        th = cli.fit_per_class_thresholds_val_only(vp, self.val_ref_y, source_split="validation")
        fixed, _ = cli.compute_exact_metrics(self.test_ref_y, tp, 0.5)
        tuned, _ = cli.compute_exact_metrics(self.test_ref_y, tp, th)
        self.assertAlmostEqual(tuned["macro_f1"], 0.632941, places=6)
        self.assertAlmostEqual(fixed["macro_f1"], 0.630884, places=6)
        self.assertAlmostEqual(tuned["micro_f1"], 0.648576, places=6)
        self.assertAlmostEqual(tuned["macro_average_precision"], 0.687815, places=6)

    def test_verified_4a_ensemble_metrics(self) -> None:
        for exp_name, (exp_mf1_opt, exp_mf1_05, exp_map) in VERIFIED_4A_ENSEMBLES.items():
            ens_dir = REPO_ROOT / "artifacts" / "verified" / exp_name / "ensemble"
            vp = np.load(ens_dir / "val_probs.npy", allow_pickle=False)
            tp = np.load(ens_dir / "test_probs.npy", allow_pickle=False)
            th = cli.fit_per_class_thresholds_val_only(vp, self.val_ref_y, source_split="validation")
            fixed, _ = cli.compute_exact_metrics(self.test_ref_y, tp, 0.5)
            tuned, _ = cli.compute_exact_metrics(self.test_ref_y, tp, th)
            self.assertAlmostEqual(tuned["macro_f1"], exp_mf1_opt, places=6, msg=exp_name)
            self.assertAlmostEqual(fixed["macro_f1"], exp_mf1_05, places=6, msg=exp_name)
            self.assertAlmostEqual(tuned["macro_average_precision"], exp_map, places=6, msg=exp_name)

    def test_paired_bootstrap_and_holm_bonferroni_properties(self) -> None:
        a0_dir = REPO_ROOT / "artifacts" / "verified" / "4a_A0_baseline_cls_wbce" / "ensemble"
        a3_dir = REPO_ROOT / "artifacts" / "verified" / "4a_A3_emovis_mean_asl_cb" / "ensemble"
        a0_th, _ = cli.load_thresholds_any(a0_dir)
        a3_th, _ = cli.load_thresholds_any(a3_dir)
        a0_pred = (np.load(a0_dir / "test_probs.npy", allow_pickle=False) >= a0_th.reshape(1, -1)).astype(np.int8)
        a3_pred = (np.load(a3_dir / "test_probs.npy", allow_pickle=False) >= a3_th.reshape(1, -1)).astype(np.int8)

        res1 = cli.paired_bootstrap_fast(self.test_ref_y, a0_pred, a3_pred, iterations=200, seed=42)
        res2 = cli.paired_bootstrap_fast(self.test_ref_y, a0_pred, a3_pred, iterations=200, seed=42)
        self.assertEqual(res1, res2)

        rev = cli.paired_bootstrap_fast(self.test_ref_y, a3_pred, a0_pred, iterations=200, seed=42)
        self.assertAlmostEqual(res1["delta"], -rev["delta"], places=12)

        ident = cli.paired_bootstrap_fast(self.test_ref_y, a3_pred, a3_pred, iterations=200, seed=42)
        self.assertEqual(ident["delta"], 0.0)
        self.assertEqual(ident["p_two_sided_centered"], 1.0)

        adjusted = cli.holm_bonferroni([0.001, 0.04, 0.03, 0.5])
        for a, raw in zip(adjusted, [0.004, 0.09, 0.09, 0.5]):
            self.assertAlmostEqual(a, raw, places=12)

        self.assertEqual(cli.exact_binom_two_sided_half(0, 0), 1.0)
        self.assertAlmostEqual(
            cli.exact_binom_two_sided_half(3, 15),
            cli.exact_binom_two_sided_half(12, 15),
            places=12,
        )


class TestCLISafetyAndRegistry(unittest.TestCase):
    def test_cli_overwrite_protection_and_mixed_architecture_guard(self) -> None:
        hist_ens = REPO_ROOT / "artifacts" / "historical" / "c3_historical_ensemble_06329" / "ensemble"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "metrics_out"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "emovis_cli.py"),
                "compute-metrics",
                "--val-probs", str(hist_ens / "val_probs.npy"),
                "--val-targets", str(hist_ens / "val_targets.npy"),
                "--test-probs", str(hist_ens / "test_probs.npy"),
                "--test-targets", str(hist_ens / "test_targets.npy"),
                "--data-dir", str(REPO_ROOT / "data" / "vigoemotions"),
                "--output-dir", str(out_dir),
            ]
            first = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(first.returncode, 0, first.stderr)
            metrics_path = out_dir / "metrics_exact.json"
            original_mtime = metrics_path.stat().st_mtime_ns

            second = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("FileExistsError", second.stderr)
            self.assertEqual(metrics_path.stat().st_mtime_ns, original_mtime)

            a0_ckpt = REPO_ROOT / "artifacts" / "verified" / "4a_A0_baseline_cls_wbce" / "seed_42" / "best_checkpoint.pt"
            a3_ckpt = REPO_ROOT / "artifacts" / "verified" / "4a_A3_emovis_mean_asl_cb" / "seed_42" / "best_checkpoint.pt"
            if a0_ckpt.is_file() and a3_ckpt.is_file():
                mixed_dir = Path(tmpdir) / "mixed_ens"
                mixed_cmd = [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "emovis_cli.py"),
                    "build-ensemble",
                    "--seed-dirs",
                    str(a0_ckpt.parent),
                    str(a3_ckpt.parent),
                    "--data-dir", str(REPO_ROOT / "data" / "vigoemotions"),
                    "--output-dir", str(mixed_dir),
                ]
                mixed = subprocess.run(mixed_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
                self.assertNotEqual(mixed.returncode, 0)
                self.assertIn("Incompatible checkpoint architectures", mixed.stderr)

    def test_artifact_registry_and_manifest_complete(self) -> None:
        reg_path = REPO_ROOT / "reports" / "repository_audit" / "artifact_registry.json"
        manifest_path = REPO_ROOT / "reports" / "repository_audit" / "CLEANUP_MANIFEST.md"
        self.assertTrue(reg_path.is_file())
        self.assertTrue(manifest_path.is_file())
        self.assertTrue((REPO_ROOT / "outputs" / "README.md").is_file())

        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        self.assertEqual(registry["total_artifacts"], len(registry["artifacts"]))
        self.assertGreaterEqual(registry["total_artifacts"], 1000)

        has_local_quarantine = (REPO_ROOT / "artifacts" / "quarantine").is_dir()
        missing = []
        for entry in registry["artifacts"]:
            rel = entry["current_relative_path"]
            if not has_local_quarantine and (rel.startswith("artifacts/quarantine/") or rel.endswith(".pt")):
                continue
            if not (REPO_ROOT / rel).exists():
                missing.append(rel)
        self.assertEqual(missing, [], f"Registry references missing files: {missing[:10]}")


if __name__ == "__main__":
    unittest.main()
