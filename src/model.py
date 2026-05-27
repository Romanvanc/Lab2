from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x * self.scale + self.pe[:, : x.size(1)])


class MultiModalClassifier(nn.Module):
    """Video/audio classifier with mode-specific ablations via zeroed branches."""

    def __init__(
        self,
        num_classes: int,
        video_dim: int = 512,
        audio_dim: int = 128,
        hidden_dim: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.25,
        max_frames: int = 12,
    ):
        super().__init__()
        self.video_input = nn.Linear(video_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=max_frames, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.video_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            enable_nested_tensor=False,
        )
        self.video_norm = nn.LayerNorm(hidden_dim)
        self.audio_encoder = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        x = self.video_input(video)
        x = self.pos_encoder(x)
        x = self.video_encoder(x)
        return self.video_norm(x.mean(dim=1))

    def forward(self, video: torch.Tensor, audio: torch.Tensor, mode: str = "video_audio") -> torch.Tensor:
        if mode not in {"video_audio", "video_only", "audio_only"}:
            raise ValueError("mode must be one of: video_audio, video_only, audio_only")

        batch_size = video.shape[0]
        hidden_dim = self.video_input.out_features
        if mode == "audio_only":
            video_repr = torch.zeros(batch_size, hidden_dim, device=video.device, dtype=video.dtype)
        else:
            video_repr = self.encode_video(video)

        if mode == "video_only":
            audio_repr = torch.zeros(batch_size, hidden_dim, device=audio.device, dtype=audio.dtype)
        else:
            audio_repr = self.audio_encoder(audio)

        return self.classifier(torch.cat([video_repr, audio_repr], dim=1))
