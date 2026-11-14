"""Read the release manifest and verify the files it describes."""

import hashlib
import json
from pathlib import Path


RELEASE_DIR = Path(__file__).resolve().parent / "assets"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_artifact(bundle, descriptor):
    relative = Path(descriptor["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid artifact path {relative}")
    path = bundle / relative
    if path.stat().st_size != descriptor["size"]:
        raise ValueError(f"Unexpected size for {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != descriptor["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path
