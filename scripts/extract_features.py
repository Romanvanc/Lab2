#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import compute_audio_features, encode_clip_pixel_values, extract_audio_waveform, extract_frames  # noqa: E402


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CLIP frame embeddings and log-mel audio features.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "manifest.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "features.npz")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick debugging.")
    return parser.parse_args()


@torch.no_grad()
def encode_video(model: CLIPModel, processor: CLIPImageProcessor, frames, device: torch.device) -> np.ndarray:
    batch = processor(images=frames, return_tensors="pt")
    pixel_values = batch["pixel_values"].to(device)
    features = encode_clip_pixel_values(model, pixel_values)
    return features.detach().cpu().numpy().astype(np.float32)


def main() -> int:
    args = parse_args()
    with (PROJECT_ROOT / "configs" / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest = pd.read_csv(args.manifest)
    if args.limit:
        manifest = manifest.head(args.limit).copy()

    device = choose_device()
    model_name = cfg["features"]["image_model"]
    print(f"Device: {device}")
    print(f"Loading image model: {model_name}")
    processor = CLIPImageProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()

    video_features = []
    audio_features = []
    labels = []
    video_ids = []
    splits = []
    kept_rows = []
    num_frames = int(cfg["features"]["num_frames"])
    sample_rate = int(cfg["features"]["sample_rate"])
    n_mels = int(cfg["features"]["n_mels"])

    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Extracting"):
        video_path = Path(str(row["local_path"]))
        if not video_path.exists():
            print(f"Skip missing video: {video_path}")
            continue
        try:
            frames = extract_frames(video_path, num_frames=num_frames)
            video_emb = encode_video(model, processor, frames, device=device)
            waveform, sr = extract_audio_waveform(video_path, sample_rate=sample_rate)
            audio_feat = compute_audio_features(waveform, sample_rate=sr, n_mels=n_mels)
        except Exception as exc:  # Keep long extraction runs moving; manifest records successful rows.
            print(f"Skip failed feature extraction for {row['video_id']}: {exc}")
            continue

        video_features.append(video_emb)
        audio_features.append(audio_feat)
        labels.append(int(row["label"]))
        video_ids.append(str(row["video_id"]))
        splits.append(str(row["split"]))
        kept_rows.append(row)

    if not video_features:
        raise RuntimeError("No features were extracted.")

    feature_manifest = pd.DataFrame(kept_rows)
    feature_manifest.to_csv(PROJECT_ROOT / "data" / "feature_manifest.csv", index=False)
    np.savez_compressed(
        args.output,
        video_emb=np.asarray(video_features, dtype=np.float32),
        audio_feat=np.asarray(audio_features, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        video_ids=np.asarray(video_ids),
        splits=np.asarray(splits),
        class_names=np.asarray(cfg["data"]["classes"]),
    )
    print(f"Saved features: {args.output}")
    print(f"video_emb: {np.asarray(video_features).shape}")
    print(f"audio_feat: {np.asarray(audio_features).shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
