#!/usr/bin/env python3
"""Fetch the pinned RealEstate10K test chunks for the mesh and stress runs."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2] / "data/re10k/test"
REVISION = "83aa397662aed983ecd6525ccf5fd2b344197f0d"
BASE_URL = f"https://huggingface.co/datasets/lhmd/re10k_torch/resolve/{REVISION}/test"
SHA256 = {
    "index.json": "bc03661fe78021d96403bbcbff5e22e4f6b5107b3f5a86cbc8accd7502434c39",
    "000000.torch": "f709909d8a20138bbfcac70fb155b8aeaf1305aa7309fda6293317d7e63fc442",
    "000001.torch": "0b6d5a4ed261fd5218df3491bfb4bd2ec55d7660c5c10b5bd32b654df15421e3",
    "000002.torch": "c30751d19bc4692d51ee2f45fb5ceed1950a62304781878ae85fc4ea89cbc7f9",
    "000004.torch": "c220072706108ef878a525de72ffc6e98b50bdb87b0fe3e7a991043efe27d04d",
    "000256.torch": "c05b2ed16612086ca8eb3709dcc4914c36d3ed8d8ba165ab7d799aad77dc075e",
    "000474.torch": "e082907c2b6a5bd3403baaa179c5fecf1680b5f0f52c55dbeb7ac2a48692028f",
}


def verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected}, got {digest.hexdigest()}.")


def fetch(path: Path, expected: str, check_only: bool) -> None:
    if path.exists() or check_only:
        verify(path, expected)
        return
    print(f"Downloading {path.name}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep incomplete or corrupt files out of the dataset loader's *.torch glob.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        with urlopen(f"{BASE_URL}/{path.name}", timeout=120) as response, candidate.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify(candidate, expected)
        candidate.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing files offline.")
    args = parser.parse_args()
    for name, digest in SHA256.items():
        try:
            fetch(ROOT / name, digest, args.check)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{name}: {exc}\n")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
