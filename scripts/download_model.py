"""Fetch the pinned benchmark checkpoint, or inspect its download plan."""

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Query metadata without downloading weight files")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    config = json.loads((ROOT / "configs/baseline.json").read_text())
    target = ROOT / config["model_id_or_path"]
    result = snapshot_download(
        repo_id=config["model_repository"], revision=config["model_revision"],
        local_dir=target, dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps([asdict(row) if is_dataclass(row) else str(row)
                          for row in result], indent=2, default=str))
    else:
        print(f"Checkpoint ready at {result}")


if __name__ == "__main__":
    main()
