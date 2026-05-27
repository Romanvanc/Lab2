from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import wavfile
from scipy.signal import stft


def pad_or_sample_frames(frames: list[np.ndarray], num_frames: int) -> list[np.ndarray]:
    """Return exactly num_frames frames by uniform sampling or repeating the last frame."""
    if not frames:
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(num_frames)]
    if len(frames) >= num_frames:
        indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
        return [frames[int(idx)] for idx in indices]
    padded = list(frames)
    while len(padded) < num_frames:
        padded.append(frames[-1])
    return padded


def extract_frames(video_path: Path, num_frames: int = 12) -> list[Image.Image]:
    """Extract video frames with ffmpeg and return PIL images."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        frame_pattern = tmp_dir / "frame_%04d.jpg"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            "fps=1,scale=224:224:force_original_aspect_ratio=increase,crop=224:224",
            "-q:v",
            "3",
            str(frame_pattern),
        ]
        subprocess.run(cmd, check=False, capture_output=True)
        arrays = [
            np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            for path in sorted(tmp_dir.glob("frame_*.jpg"))
        ]
    sampled = pad_or_sample_frames(arrays, num_frames)
    return [Image.fromarray(frame).convert("RGB") for frame in sampled]


def encode_clip_pixel_values(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Return normalized CLIP image embeddings across transformers API variants."""
    image_features = model.get_image_features(pixel_values=pixel_values)
    if not isinstance(image_features, torch.Tensor):
        vision_output = model.vision_model(pixel_values=pixel_values)
        image_features = model.visual_projection(vision_output.pooler_output)
    return torch.nn.functional.normalize(image_features, dim=1)


def _hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, n_fft_bins: int, n_mels: int, f_min: float = 0.0) -> np.ndarray:
    f_max = sample_rate / 2.0
    mel_points = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft_bins - 1) * hz_points / f_max).astype(int)
    filters = np.zeros((n_mels, n_fft_bins), dtype=np.float32)
    for mel_idx in range(1, n_mels + 1):
        left, center, right = bin_points[mel_idx - 1 : mel_idx + 2]
        if center == left:
            center += 1
        if right == center:
            right += 1
        for fft_idx in range(left, center):
            if 0 <= fft_idx < n_fft_bins:
                filters[mel_idx - 1, fft_idx] = (fft_idx - left) / max(center - left, 1)
        for fft_idx in range(center, right):
            if 0 <= fft_idx < n_fft_bins:
                filters[mel_idx - 1, fft_idx] = (right - fft_idx) / max(right - center, 1)
    return filters


def compute_audio_features(waveform: np.ndarray, sample_rate: int = 16_000, n_mels: int = 64) -> np.ndarray:
    """Compute log-mel mean/std statistics with shape (n_mels * 2,)."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if waveform.size == 0:
        waveform = np.zeros(sample_rate, dtype=np.float32)
    max_abs = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if max_abs > 1.0:
        waveform = waveform / max_abs

    _, _, zxx = stft(
        waveform,
        fs=sample_rate,
        nperseg=400,
        noverlap=240,
        nfft=512,
        padded=False,
        boundary=None,
    )
    power = np.abs(zxx).astype(np.float32) ** 2
    if power.ndim != 2 or power.shape[1] == 0:
        power = np.zeros((257, 1), dtype=np.float32)
    filters = _mel_filterbank(sample_rate, power.shape[0], n_mels)
    mel = filters @ power
    log_mel = np.log1p(mel)
    mean = log_mel.mean(axis=1)
    std = log_mel.std(axis=1)
    return np.concatenate([mean, std]).astype(np.float32)


def extract_audio_waveform(video_path: Path, sample_rate: int = 16_000) -> tuple[np.ndarray, int]:
    """Extract mono PCM audio from a video using ffmpeg."""
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(wav_path),
        ]
        subprocess.run(cmd, check=False, capture_output=True)
        if not wav_path.exists():
            return np.zeros(sample_rate, dtype=np.float32), sample_rate
        sr, data = wavfile.read(wav_path)
    data = data.astype(np.float32)
    if data.dtype.kind in {"i", "u"}:
        data = data / np.iinfo(data.dtype).max
    return data.reshape(-1), int(sr)
