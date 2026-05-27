from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PET_CLASSES = ["Dogs", "Cats", "Small and Furry", "Fish", "Horses", "Birds"]
SOURCE_CATEGORY = "Pets and Animals"
DEFAULT_LOCAL_METADATA = Path(
    "/Users/levan/Desktop/lab_2/new-implement/TorchVisionVideo/data/HowTo100M_v1.csv"
)


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    duration: float
    title: str


def resolve_metadata_path(project_root: Path, requested_path: str | Path | None = None) -> Path:
    """Return a usable HowTo100M metadata CSV path, copying the known local CSV if needed."""
    if requested_path:
        path = Path(requested_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Metadata CSV not found: {path}")

    data_path = project_root / "data" / "HowTo100M_v1.csv"
    if data_path.exists():
        return data_path

    if DEFAULT_LOCAL_METADATA.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DEFAULT_LOCAL_METADATA, data_path)
        return data_path

    raise FileNotFoundError(
        "HowTo100M_v1.csv not found. Download metadata from "
        "https://www.di.ens.fr/willow/research/howto100m/ and place it in data/."
    )


def filter_pet_metadata(metadata: pd.DataFrame, classes: list[str] | None = None) -> pd.DataFrame:
    """Filter HowTo100M rows to the selected Pets and Animals subcategories."""
    classes = classes or PET_CLASSES
    required = {"video_id", "category_1", "category_2", "rank", "task_id"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

    label_map = {class_name: idx for idx, class_name in enumerate(classes)}
    filtered = metadata[
        (metadata["category_1"] == SOURCE_CATEGORY) & metadata["category_2"].isin(classes)
    ].copy()
    filtered = filtered.drop_duplicates("video_id")
    filtered["label"] = filtered["category_2"].map(label_map).astype(int)
    filtered = filtered.sort_values(["label", "rank", "video_id"]).reset_index(drop=True)
    return filtered


def make_stratified_splits(
    manifest: pd.DataFrame,
    random_seed: int = 42,
    test_size: float = 0.15,
    val_size: float = 0.15,
) -> pd.DataFrame:
    """Add a train/val/test split column with per-class stratification."""
    if "label" not in manifest.columns:
        raise ValueError("Manifest must contain a label column.")
    if manifest["label"].value_counts().min() < 3:
        raise ValueError("Each class needs at least 3 videos for train/val/test splits.")

    rng = np.random.default_rng(random_seed)
    split_parts = []
    for _, class_rows in manifest.groupby("label", sort=True):
        class_rows = class_rows.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        n_rows = len(class_rows)
        n_test = max(1, int(round(n_rows * test_size)))
        n_val = max(1, int(round(n_rows * val_size)))
        if n_test + n_val >= n_rows:
            n_test = 1
            n_val = 1
        test = class_rows.iloc[:n_test].assign(split="test")
        val = class_rows.iloc[n_test : n_test + n_val].assign(split="val")
        train = class_rows.iloc[n_test + n_val :].assign(split="train")
        split_parts.extend([train, val, test])

    result = pd.concat(split_parts, ignore_index=True)
    return result.sort_values(["split", "label", "video_id"]).reset_index(drop=True)


def youtube_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def probe_video(video_id: str, timeout: int = 25) -> VideoInfo | None:
    """Return lightweight metadata for an accessible YouTube video, else None."""
    cmd = [
        "yt-dlp",
        "--simulate",
        "--no-warnings",
        "--print",
        "%(id)s\t%(duration)s\t%(title)s",
        youtube_url(video_id),
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None

    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    parts = line.split("\t", 2)
    if len(parts) != 3:
        return None
    try:
        duration = float(parts[1])
    except ValueError:
        duration = 0.0
    return VideoInfo(video_id=parts[0], duration=duration, title=parts[2])


def download_clip(video_id: str, output_dir: Path, clip_seconds: int = 30, timeout: int = 240) -> Path | None:
    """Download the first clip_seconds seconds of a YouTube video at up to 360p."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob(f"{video_id}.*"))
    for path in existing:
        if path.suffix.lower() in {".mp4", ".mkv", ".webm"} and path.stat().st_size > 0:
            return path

    output_template = str(output_dir / "%(id)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--download-sections",
        f"*0-{clip_seconds}",
        "--force-keyframes-at-cuts",
        "-f",
        "bv*[height<=360]+ba/b[height<=360]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        output_template,
        "--print",
        "after_move:filepath",
        youtube_url(video_id),
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None

    paths = [Path(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
    for path in reversed(paths):
        if path.exists() and path.stat().st_size > 0:
            return path

    existing = sorted(output_dir.glob(f"{video_id}.*"))
    return existing[0] if existing else None


def build_balanced_manifest(
    metadata: pd.DataFrame,
    target_per_class: int,
    videos_dir: Path,
    clip_seconds: int,
    max_candidates_per_class: int = 500,
    download: bool = True,
) -> pd.DataFrame:
    """Probe/download videos until a balanced manifest can be formed."""
    rows_by_class: dict[str, list[dict]] = {class_name: [] for class_name in PET_CLASSES}

    for class_name in PET_CLASSES:
        candidates = metadata[metadata["category_2"] == class_name].head(max_candidates_per_class)
        print(f"Collecting class {class_name}...", flush=True)
        for _, row in candidates.iterrows():
            if len(rows_by_class[class_name]) >= target_per_class:
                break
            video_id = str(row["video_id"])
            info = probe_video(video_id)
            if info is None or info.duration <= 0:
                continue
            local_path = ""
            status = "available"
            if download:
                path = download_clip(video_id, videos_dir, clip_seconds=clip_seconds)
                if path is None:
                    continue
                local_path = str(path)
                status = "downloaded"
            rows_by_class[class_name].append(
                {
                    "video_id": video_id,
                    "category_2": class_name,
                    "label": PET_CLASSES.index(class_name),
                    "duration": info.duration,
                    "title": info.title,
                    "download_status": status,
                    "local_path": local_path,
                }
            )
            print(
                f"  {class_name}: {len(rows_by_class[class_name])}/{target_per_class} "
                f"{video_id} ({status})",
                flush=True,
            )

    usable = min(len(rows) for rows in rows_by_class.values())
    if usable < 3:
        counts = {key: len(value) for key, value in rows_by_class.items()}
        raise RuntimeError(f"Could not collect enough accessible videos per class: {counts}")
    usable = min(usable, target_per_class)
    balanced_rows = []
    for class_name in PET_CLASSES:
        balanced_rows.extend(rows_by_class[class_name][:usable])
    return pd.DataFrame(balanced_rows)


def write_label_files(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    label2id = {class_name: idx for idx, class_name in enumerate(PET_CLASSES)}
    id2label = {str(idx): class_name for class_name, idx in label2id.items()}
    (data_dir / "label2id.json").write_text(json.dumps(label2id, indent=2), encoding="utf-8")
    (data_dir / "id2label.json").write_text(json.dumps(id2label, indent=2), encoding="utf-8")
