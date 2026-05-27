#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import compute_metrics  # noqa: E402
from src.model import MultiModalClassifier  # noqa: E402
from src.plotting import (  # noqa: E402
    plot_confusion,
    plot_modality_comparison,
    plot_per_class_accuracy,
    plot_training_history,
)
from src.reporting import write_readme  # noqa: E402


class FeatureDataset(Dataset):
    def __init__(self, video: np.ndarray, audio: np.ndarray, labels: np.ndarray):
        self.video = video
        self.audio = audio
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "video": torch.tensor(self.video[idx], dtype=torch.float32),
            "audio": torch.tensor(self.audio[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate video/audio classifiers.")
    parser.add_argument("--mode", choices=["video_only", "audio_only", "video_audio", "all"], default="all")
    parser.add_argument("--features", type=Path, default=PROJECT_ROOT / "data" / "features.npz")
    return parser.parse_args()


def class_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_loaders(data: dict, batch_size: int) -> tuple[dict[str, DataLoader], dict[str, np.ndarray]]:
    splits = data["splits"].astype(str)
    arrays = {}
    loaders = {}
    for split in ("train", "val", "test"):
        mask = splits == split
        arrays[split] = mask
        dataset = FeatureDataset(data["video_emb"][mask], data["audio_feat"][mask], data["labels"][mask])
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"), num_workers=0)
    return loaders, arrays


def train_one_mode(mode: str, data: dict, cfg: dict, device: torch.device, output_dir: Path) -> dict:
    class_names = [str(name) for name in data["class_names"]]
    loaders, masks = make_loaders(data, int(cfg["training"]["batch_size"]))
    train_labels = data["labels"][masks["train"]]
    model = MultiModalClassifier(
        num_classes=len(class_names),
        video_dim=int(cfg["features"]["video_dim"]),
        audio_dim=int(cfg["features"]["audio_dim"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        nhead=int(cfg["model"]["nhead"]),
        num_encoder_layers=int(cfg["model"]["num_encoder_layers"]),
        dim_feedforward=int(cfg["model"]["dim_feedforward"]),
        dropout=float(cfg["model"]["dropout"]),
        max_frames=int(cfg["features"]["num_frames"]),
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_labels, len(class_names), device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["training"]["epochs"]))

    def run_epoch(loader: DataLoader, train: bool):
        model.train(train)
        total_loss = 0.0
        total = 0
        correct = 0
        preds_all = []
        labels_all = []
        probs_all = []
        for batch in loader:
            video = batch["video"].to(device)
            audio = batch["audio"].to(device)
            labels = batch["label"].to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(video, audio, mode=mode)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            total_loss += float(loss.item()) * labels.size(0)
            total += labels.size(0)
            correct += int((preds == labels).sum().item())
            preds_all.extend(preds.detach().cpu().numpy())
            labels_all.extend(labels.detach().cpu().numpy())
            probs_all.extend(probs.detach().cpu().numpy())
        return {
            "loss": total_loss / max(total, 1),
            "acc": correct / max(total, 1),
            "preds": np.asarray(preds_all),
            "labels": np.asarray(labels_all),
            "probs": np.asarray(probs_all),
        }

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1_macro": []}
    best_val_f1 = -1.0
    best_epoch = 0
    patience = int(cfg["training"]["patience"])
    stale_epochs = 0
    best_path = output_dir / f"best_model_{mode}.pt"

    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        train_result = run_epoch(loaders["train"], train=True)
        with torch.no_grad():
            val_result = run_epoch(loaders["val"], train=False)
        scheduler.step()
        val_metrics = compute_metrics(val_result["labels"], val_result["preds"], val_result["probs"], k=3)
        history["train_loss"].append(train_result["loss"])
        history["val_loss"].append(val_result["loss"])
        history["train_acc"].append(train_result["acc"])
        history["val_acc"].append(val_result["acc"])
        history["val_f1_macro"].append(val_metrics["f1_macro"])
        print(
            f"{mode} epoch {epoch:02d}: "
            f"train_loss={train_result['loss']:.4f} val_loss={val_result['loss']:.4f} "
            f"val_acc={val_result['acc']:.4f} val_f1={val_metrics['f1_macro']:.4f}"
        )
        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), best_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    with torch.no_grad():
        test_result = run_epoch(loaders["test"], train=False)
    test_metrics = compute_metrics(test_result["labels"], test_result["preds"], test_result["probs"], k=3)
    return {
        "mode": mode,
        "best_epoch": best_epoch,
        "best_val_f1_macro": float(best_val_f1),
        "history": {key: [float(x) for x in value] for key, value in history.items()},
        "test_metrics": test_metrics,
        "test_predictions": test_result["preds"].astype(int).tolist(),
        "test_labels": test_result["labels"].astype(int).tolist(),
        "test_probabilities": test_result["probs"].astype(float).tolist(),
        "model_path": str(best_path),
    }


def main() -> int:
    args = parse_args()
    with (PROJECT_ROOT / "configs" / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg["data"]["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    data = dict(np.load(args.features, allow_pickle=True))
    data["class_names"] = data["class_names"].astype(str)
    data["splits"] = data["splits"].astype(str)

    device = choose_device()
    print(f"Device: {device}")
    modes = ["video_only", "audio_only", "video_audio"] if args.mode == "all" else [args.mode]
    results_by_mode = {}
    for mode in modes:
        results_by_mode[mode] = train_one_mode(mode, data, cfg, device, output_dir)

    if set(results_by_mode) != {"video_only", "audio_only", "video_audio"}:
        only_mode = next(iter(results_by_mode))
        for missing in {"video_only", "audio_only", "video_audio"} - set(results_by_mode):
            results_by_mode[missing] = results_by_mode[only_mode]

    class_names = [str(name) for name in data["class_names"]]
    fusion = results_by_mode["video_audio"]
    y_true = np.asarray(fusion["test_labels"], dtype=int)
    y_pred = np.asarray(fusion["test_predictions"], dtype=int)

    report_text = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    fig = plot_training_history(fusion["history"])
    fig.savefig(output_dir / "training_history.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_confusion(y_true, y_pred, class_names)
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, per_class_accuracy = plot_per_class_accuracy(y_true, y_pred, class_names)
    fig.savefig(output_dir / "per_class_accuracy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_modality_comparison(results_by_mode)
    fig.savefig(output_dir / "modality_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    manifest_path = PROJECT_ROOT / "data" / "feature_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.read_csv(PROJECT_ROOT / "data" / "manifest.csv")
    class_counts = manifest["category_2"].value_counts().reindex(class_names).fillna(0).astype(int).to_dict()
    split_counts = manifest["split"].value_counts().reindex(["train", "val", "test"]).fillna(0).astype(int).to_dict()
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    errors = [
        (class_names[true], class_names[pred])
        for true, pred in zip(y_true, y_pred)
        if int(true) != int(pred)
    ]
    result_payload = {
        "config": cfg,
        "dataset": {
            "num_samples": int(len(data["labels"])),
            "class_names": class_names,
            "class_counts": class_counts,
            "split_counts": split_counts,
            "video_shape": list(data["video_emb"].shape),
            "audio_shape": list(data["audio_feat"].shape),
        },
        "modes": results_by_mode,
        "fusion_per_class_accuracy": per_class_accuracy,
        "fusion_confusion_matrix": cm.astype(int).tolist(),
        "top_errors": [
            {"true": true, "predicted": predicted, "count": int(count)}
            for (true, predicted), count in Counter(errors).most_common(10)
        ],
    }
    (output_dir / "results.json").write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(
        PROJECT_ROOT,
        source_url="https://www.di.ens.fr/willow/research/howto100m/",
        paper_url="https://arxiv.org/abs/1906.03327",
        sample_url="https://github.com/Boomrock/TransformVisionTorch/tree/Lab2",
    )
    print(report_text)
    print(f"Saved results to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
