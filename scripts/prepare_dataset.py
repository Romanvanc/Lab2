#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (  # noqa: E402
    build_balanced_manifest,
    filter_pet_metadata,
    make_stratified_splits,
    resolve_metadata_path,
    write_label_files,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a balanced HowTo100M Pets video subset.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="Path to HowTo100M_v1.csv.")
    parser.add_argument("--target-per-class", type=int, default=None, help="Accessible videos per class.")
    parser.add_argument("--max-candidates-per-class", type=int, default=500)
    parser.add_argument("--skip-download", action="store_true", help="Only probe availability; do not download clips.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with (PROJECT_ROOT / "configs" / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = PROJECT_ROOT / "data"
    videos_dir = data_dir / "videos"
    data_dir.mkdir(exist_ok=True)

    metadata_path = resolve_metadata_path(PROJECT_ROOT, args.metadata_csv)
    target_per_class = args.target_per_class or int(cfg["data"]["target_per_class"])
    clip_seconds = int(cfg["data"]["clip_seconds"])

    print(f"Metadata: {metadata_path}")
    print(f"Target per class: {target_per_class}")
    metadata = pd.read_csv(metadata_path)
    pet_metadata = filter_pet_metadata(metadata, cfg["data"]["classes"])
    print("Available metadata rows by class:")
    print(pet_metadata["category_2"].value_counts().to_string())

    balanced = build_balanced_manifest(
        pet_metadata,
        target_per_class=target_per_class,
        videos_dir=videos_dir,
        clip_seconds=clip_seconds,
        max_candidates_per_class=args.max_candidates_per_class,
        download=not args.skip_download,
    )
    split_manifest = make_stratified_splits(
        balanced,
        random_seed=int(cfg["data"]["random_seed"]),
        test_size=float(cfg["data"]["test_size"]),
        val_size=float(cfg["data"]["val_size"]),
    )
    manifest_path = data_dir / "manifest.csv"
    split_manifest.to_csv(manifest_path, index=False)
    write_label_files(data_dir)

    print(f"Saved manifest: {manifest_path}")
    print("Rows by split:")
    print(split_manifest.groupby(["split", "category_2"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
