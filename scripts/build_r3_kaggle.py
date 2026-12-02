"""Stage a private, one-row Kaggle script locally. Submission is a separate operation."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

if __package__:
    from .r3_kaggle_entry import CODE, DATASET, REFERENCE, RESOURCES, validate_receipt
else:
    from r3_kaggle_entry import CODE, DATASET, REFERENCE, RESOURCES, validate_receipt

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.owner):
        raise ValueError("Invalid owner")
    if not re.fullmatch(fr"R3-{args.cell}-S{args.seed}-A[0-9]{{2,}}", args.run_id):
        raise ValueError("Run ID must match the cell and seed")
    if args.dataset_version < 1:
        raise ValueError("Expected a positive proposed dataset version")
    if args.stage_dir.exists():
        raise FileExistsError(args.stage_dir)
    contract = json.loads(args.reference_contract.read_text(encoding="utf-8-sig"))
    ref_bytes = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if sha(ref_bytes) != REFERENCE:
        raise ValueError("Unexpected R1 reference contract")
    config = f"configs/canonical/{args.cell.lower()}_r3_matched.yaml"
    files = {"reference.json": ref_bytes}
    for name in (*CODE, *RESOURCES, config):
        raw = (ROOT / name).read_bytes()
        files[name] = raw.replace(b"\r\n", b"\n")
    reference_names = {"scripts/run_decisive_ablations.py": "run_decisive_ablations.py"}
    for name in (*RESOURCES, "scripts/run_decisive_ablations.py"):
        expected = contract["bundle_files"][reference_names.get(name, name)]
        if sha(files[name]) != expected:
            # R1 froze its text resources with Windows line endings. Restore
            # that exact representation only when its digest proves identity.
            crlf = files[name].replace(b"\n", b"\r\n") if name.endswith((".json", ".txt")) else b""
            if not crlf or sha(crlf) != expected:
                raise ValueError(f"Frozen R1 file mismatch: {name}")
            files[name] = crlf
    base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    row = dict(cell=args.cell, seed=args.seed, run_id=args.run_id, base_commit=base_commit,
               dataset=DATASET, expected_dataset_version=args.dataset_version, config=config,
               config_sha256=sha(files[config]), files={n: sha(b) for n, b in files.items()})
    files["row.json"] = json.dumps(row, sort_keys=True).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, value in sorted(files.items()):
            member = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            archive.writestr(member, value, compress_type=zipfile.ZIP_DEFLATED)
    payload = out.getvalue()
    fingerprint = sha(payload)
    receipt_bytes = None
    stage_args = []
    if args.mode == "train":
        if not args.preflight_receipt or args.verified_dataset_version != args.dataset_version:
            raise ValueError("Training staging requires the matching receipt and operator-verified dataset version")
        receipt = json.loads(args.preflight_receipt.read_text(encoding="utf-8-sig"))
        validate_receipt(receipt, row, fingerprint, contract)
        receipt_bytes = json.dumps(receipt, sort_keys=True, ensure_ascii=False).encode()
        stage_args = ["--preflight-receipt", "accepted_preflight.json", "--verified-dataset-version",
                      str(args.verified_dataset_version)]
    elif args.preflight_receipt or args.verified_dataset_version is not None:
        raise ValueError("Receipt and verified version apply only to training staging")
    stage_dir = args.stage_dir
    slug = "emovis-" + args.run_id.lower() + "-" + args.mode
    metadata = dict(id=f"{args.owner}/{slug}", title=slug, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                    dataset_sources=[f"{DATASET}/{args.dataset_version}"],
                    competition_sources=[], model_sources=[], kernel_sources=[])
    wrapper = f"""import argparse, base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
parser = argparse.ArgumentParser(description='Run one staged EmoViS row')
parser.add_argument('--verify-only', action='store_true')
options = parser.parse_args()
payload = base64.b64decode({base64.b64encode(payload).decode()!r})
if hashlib.sha256(payload).hexdigest() != {fingerprint!r}:
    raise ValueError('Corrupt job payload')
with tempfile.TemporaryDirectory(prefix='emovis-r3-') as tmp:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(tmp)
    receipt_bytes = {receipt_bytes!r}
    if receipt_bytes is not None:
        (Path(tmp) / 'accepted_preflight.json').write_bytes(receipt_bytes)
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0', PYTHONPATH=tmp,
               PYTHONHASHSEED={str(args.seed)!r})
    command = [sys.executable, str(Path(tmp)/'scripts/r3_kaggle_entry.py'), {args.mode!r}, {fingerprint!r}, *{stage_args!r}]
    if options.verify_only:
        command.append('--verify-only')
    subprocess.run(command, cwd=tmp, env=env, check=True)
"""
    compile(wrapper, "run.py", "exec")
    stage_dir.mkdir(parents=True)
    (stage_dir / "run.py").write_text(wrapper, encoding="utf-8")
    (stage_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (stage_dir / "stage_manifest.json").write_text(json.dumps({
        **row, "kernel": metadata["id"], "mode": args.mode, "payload_sha256": fingerprint,
        "wrapper_sha256": sha((stage_dir / "run.py").read_bytes()),
        "kernel_metadata_sha256": sha((stage_dir / "kernel-metadata.json").read_bytes()),
        "preflight_receipt_sha256": None if receipt_bytes is None else sha(receipt_bytes),
        "submitted": False,
    }, indent=2), encoding="utf-8")
    print(json.dumps(dict(stage=str(stage_dir), kernel=metadata["id"], mode=args.mode,
                          payload_sha256=fingerprint, staged_files=len(files), submitted=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-contract", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--cell", choices=["F7", "F8"], required=True)
    parser.add_argument("--seed", choices=[42, 1, 7], type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-version", type=int, required=True, help="Planned Kaggle dataset version")
    parser.add_argument("--mode", choices=["preflight", "train"], default="preflight")
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--verified-dataset-version", type=int)
    stage(parser.parse_args())
