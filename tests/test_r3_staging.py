"""Exercise the real staged payload and receipt gates without a Kaggle call."""
import ast
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from scripts import r3_kaggle_entry as entry


ROOT = Path(__file__).resolve().parents[1]
_REF_CANDIDATES = (
    ROOT / "configs/contracts/shared_contract.json",
    ROOT.parent / "Reviewer03_C0_C1_seed42_20261127/shared_contract.json",
)
REF = next((p for p in _REF_CANDIDATES if p.is_file()), None)


def run(args, cwd=ROOT):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               USE_TF="0", TRANSFORMERS_NO_TF="1")
    return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", check=False)


def unpack(wrapper, dest):
    source = ast.parse(wrapper.read_text(encoding="utf-8"))
    value = next(stmt.value for stmt in source.body if isinstance(stmt, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "payload" for t in stmt.targets))
    encoded = ast.literal_eval(value.args[0])
    payload = base64.b64decode(encoded, validate=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(dest)
    return hashlib.sha256(payload).hexdigest()


class StagingTests(unittest.TestCase):
    @unittest.skipUnless(REF is not None, "Requires frozen R1 shared_contract.json (SHA-256 935e845b...)")
    def test_both_rows_package_and_verify_offline_and_reject_wrong_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {}
            runs = {}
            for cell, seed in (("F8", 42), ("F7", 1)):
                args = ["scripts/build_r3_kaggle.py", "--reference-contract", REF, "--owner", "local-review",
                        "--cell", cell, "--seed", seed, "--run-id", f"R3-{cell}-S{seed}-A01", "--dataset-version", 3]
                stage = root / f"{cell}-preflight"
                result = run([*args, "--stage-dir", stage])
                self.assertEqual(result.returncode, 0, result.stderr)
                metadata = entry.read_json(stage / "kernel-metadata.json")
                self.assertEqual(metadata["dataset_sources"], [f"{entry.DATASET}/3"])
                self.assertTrue(metadata["is_private"])
                self.assertEqual(metadata["kernel_type"], "script")
                self.assertTrue(all(metadata[name] == [] for name in ("competition_sources", "kernel_sources", "model_sources")))
                verified = run([stage / "run.py", "--verify-only"])
                self.assertEqual(verified.returncode, 0, verified.stderr)
                self.assertEqual(json.loads(verified.stdout)["training_started"], False)
                extracted = root / f"unpack-{cell}"
                fingerprint = unpack(stage / "run.py", extracted)
                stage_manifest = entry.read_json(stage / "stage_manifest.json")
                self.assertEqual(stage_manifest["payload_sha256"], fingerprint)
                self.assertFalse(stage_manifest["submitted"])
                self.assertEqual(entry.sha(stage / "run.py"), stage_manifest["wrapper_sha256"])
                self.assertEqual(entry.sha(stage / "kernel-metadata.json"), stage_manifest["kernel_metadata_sha256"])
                row, ref = (entry.read_json(extracted / name) for name in ("row.json", "reference.json"))
                self.assertEqual((row["cell"], row["seed"]), (cell, seed))
                self.assertFalse(any(Path(name).suffix == ".csv" for name in row["files"]))
                self.assertNotIn("data/emoji2vec.bin", row["files"])
                direct = run(["scripts/r3_kaggle_entry.py", "preflight", fingerprint, "--verify-only"], cwd=extracted)
                self.assertEqual(direct.returncode, 0, direct.stderr)
                cli = run(["scripts/r3_train.py", "--help"], cwd=extracted)
                self.assertEqual(cli.returncode, 0, cli.stderr)
                self.assertIn("--preflight-receipt", cli.stdout)
                manifest[cell] = (row, ref, fingerprint)
                runs[cell] = args

                source = extracted / row["config"]
                source.write_bytes(source.read_bytes() + b"\n# changed")
                altered = run(["scripts/r3_kaggle_entry.py", "preflight", fingerprint, "--verify-only"], cwd=extracted)
                self.assertNotEqual(altered.returncode, 0)
                self.assertIn("Bundle mismatch", altered.stderr)

                wrapper = stage / "run.py"
                code = wrapper.read_text(encoding="utf-8")
                bad = stage / "corrupt.py"
                bad.write_text(code.replace(repr(fingerprint), repr("0" * 64), 1), encoding="utf-8")
                corrupt = run([bad, "--verify-only"])
                self.assertNotEqual(corrupt.returncode, 0)
                self.assertIn("Corrupt job payload", corrupt.stderr)

            row, ref, fingerprint = manifest["F8"]
            # Synthetic receipt validates transport only. It is kept in this temporary fixture.
            receipt = dict(**row, status="PREFLIGHT_PASS", mode="preflight", payload_sha256=fingerprint,
                           contract_sha256=entry.digest(ref), active_cuda_index=0, active_gpu="Tesla T4",
                           actual_tensor_devices=["cuda:0"], runtime=ref["runtime"], visible_gpu_count=2,
                           data=entry.data_provenance(ref), model_revision=ref["model_revision"],
                           model_files_sha256=ref["model_files"], forward_shape=[32, 28], tokenizer_is_fast=False,
                           emoji2vec_sha256=ref["bundle_files"]["emoji2vec.bin"],
                           mounted_csv_sha256={s: ref["data"][s]["csv_sha256"] for s in entry.SPLITS},
                           training_started=False)
            receipt_file = root / "receipt.json"
            for key, value in (("mode", "train"), ("payload_sha256", "0"*64), ("seed", 7),
                               ("visible_gpu_count", 1), ("actual_tensor_devices", ["cuda:0", "cuda:1"]),
                               ("config_sha256", "0"*64), ("runtime", {}), ("training_started", True)):
                broken = dict(receipt, **{key: value})
                with self.assertRaises(ValueError, msg=key):
                    entry.validate_receipt(broken, row, fingerprint, ref)
            entry.write_json(receipt_file, {"status": "PREFLIGHT_PASS", "payload_sha256": fingerprint})
            training = root / "F8-train"
            train_args = [*runs["F8"], "--mode", "train", "--stage-dir", training, "--preflight-receipt", receipt_file]
            wrong_version = run([*train_args, "--verified-dataset-version", 2])
            self.assertNotEqual(wrong_version.returncode, 0)
            self.assertIn("operator-verified dataset version", wrong_version.stderr)
            missing_evidence = run([*train_args, "--verified-dataset-version", 3])
            self.assertNotEqual(missing_evidence.returncode, 0)
            self.assertFalse(training.exists())
            entry.write_json(receipt_file, receipt)
            other = run([*runs["F7"], "--mode", "train", "--stage-dir", root / "F7-train",
                         "--preflight-receipt", receipt_file, "--verified-dataset-version", 3])
            self.assertNotEqual(other.returncode, 0)
            self.assertIn("Preflight did not pass for this payload", other.stderr)
            valid = run([*train_args, "--verified-dataset-version", 3])
            self.assertEqual(valid.returncode, 0, valid.stderr)
            verified_train = run([training / "run.py", "--verify-only"])
            self.assertEqual(verified_train.returncode, 0, verified_train.stderr)
            self.assertEqual(json.loads(verified_train.stdout)["mode"], "train")
            self.assertFalse(json.loads(verified_train.stdout)["training_started"])
            self.assertEqual(entry.read_json(training / "stage_manifest.json")["payload_sha256"], fingerprint)

    def test_mount_uses_only_exact_lf_equivalent_content_from_named_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = {"data": {}}
            mount = root / "datasets" / entry.DATASET / "corpus"
            other = root / "other-dataset"
            other.mkdir()
            mount.mkdir(parents=True)
            for split in ("train", "val", "test"):
                raw = f"{split}\n".encode()
                ref["data"][split] = {"csv_sha256": hashlib.sha256(raw).hexdigest()}
                (other / f"{split}.csv").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "LF-equivalent corpus"):
                entry.find_data(root, ref)
            for split in ("train", "val", "test"):
                (mount / f"{split}.csv").write_bytes((other / f"{split}.csv").read_bytes())
            self.assertEqual(entry.find_data(root, ref), mount)
            (mount / "train.csv").write_bytes(b"train\r\n")
            self.assertEqual(entry.find_data(root, ref), mount)
            dest = root / "resolved"
            raw_hashes = entry.prepare_corpus(mount, dest, ref)
            self.assertEqual(raw_hashes["train"], hashlib.sha256(b"train\r\n").hexdigest())
            self.assertEqual((dest / "train.csv").read_bytes(), b"train\n")
            self.assertEqual((mount / "train.csv").read_bytes(), b"train\r\n")
            asset = mount.parent / "emoji2vec.bin"
            asset.write_bytes(b"fixed")
            ref["bundle_files"] = {"emoji2vec.bin": hashlib.sha256(b"fixed").hexdigest()}
            self.assertEqual(entry.mounted_emoji2vec(mount, ref), asset)
            asset.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Mounted Emoji2Vec"):
                entry.mounted_emoji2vec(mount, ref)
            (mount / "train.csv").write_bytes(b"changed\r\n")
            with self.assertRaisesRegex(ValueError, "LF-equivalent corpus"):
                entry.find_data(root, ref)


if __name__ == "__main__":
    unittest.main()
