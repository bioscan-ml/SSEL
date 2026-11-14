"""Download exactly the selected SSEL inference assets and verify their identities."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from ssel.release_assets import RELEASE_DIR, read_json, verified_artifact


def main() -> None:
    manifest = read_json(RELEASE_DIR / "artifacts.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", choices=sorted(manifest["models"]), default="ssel")
    args = parser.parse_args()
    model = manifest["models"][args.model]
    for expected in (manifest["shared"]["mapping"], model["checkpoint"]):
        hf_hub_download(
            repo_id=manifest["repo_id"], revision=manifest["revision"],
            filename=expected["path"], local_dir=args.bundle,
        )
        verified_artifact(args.bundle, expected)
        print(f"Verified {expected['path']}")


if __name__ == "__main__":
    main()
