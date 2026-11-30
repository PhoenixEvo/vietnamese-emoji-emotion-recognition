"""Train and export one matched R3 configuration/seed on staged inputs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.r3_training import run_attempt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "data-dir", "docs-dir", "model-dir", "emoji2vec-path", "reference-contract", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(1, 7, 42))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--payload-sha256")
    parser.add_argument("--verified-dataset-version", type=int)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0",
                        help="CPU exports are diagnostic and cannot complete a science row.")
    run_attempt(parser.parse_args(argv))


if __name__ == "__main__":
    main()
