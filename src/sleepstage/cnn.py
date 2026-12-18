"""A small 1D-CNN that reads raw EEG: the target epoch plus one epoch either side."""

from __future__ import annotations

import numpy as np

from .config import EPOCH_SAMPLES

CONTEXT = 1  # epochs on each side
WINDOW = (2 * CONTEXT + 1) * EPOCH_SAMPLES
CLIP = 10.0


def normalise_recording(x: np.ndarray) -> np.ndarray:
    """Scale a whole recording by its own standard deviation (no labels used)."""
    sd = float(x.std()) + 1e-6
    return np.clip(x / sd, -CLIP, CLIP).astype(np.float32)


def windows(x_norm: np.ndarray) -> np.ndarray:
    """(n, EPOCH_SAMPLES) -> (n, 1, WINDOW), edge-padding at the ends of the night."""
    n = len(x_norm)
    padded = np.pad(x_norm, ((CONTEXT, CONTEXT), (0, 0)), mode="edge")
    idx = np.arange(n)[:, None] + np.arange(2 * CONTEXT + 1)[None, :]
    return padded[idx].reshape(n, 1, WINDOW)


def build_model(n_classes: int = 5):
    from torch import nn

    def block(c_in, c_out, k, s=1):
        return [nn.Conv1d(c_in, c_out, k, stride=s, padding=k // 2, bias=False),
                nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]

    return nn.Sequential(
        *block(1, 32, 50, s=6),     # ~0.5 s kernel, 9000 -> 1500 samples
        nn.MaxPool1d(4),            # -> 375
        nn.Dropout(0.3),
        *block(32, 64, 9),
        *block(64, 64, 9),
        nn.MaxPool1d(3),            # -> 125
        *block(64, 128, 7),
        *block(128, 128, 7),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(128, n_classes),
    )
