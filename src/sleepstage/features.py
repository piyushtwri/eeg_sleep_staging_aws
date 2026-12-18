"""Hand-crafted per-epoch features: band powers, spectral and Hjorth descriptors.

Features for each epoch are concatenated with those of its neighbours
(context), because sleep staging depends on what happens around an epoch.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from .config import SFREQ

BANDS = {
    "delta_lo": (0.5, 2.0),
    "delta_hi": (2.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
    "gamma": (30.0, 45.0),
}
CONTEXT = 2  # epochs on each side


def _hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    var_x, var_dx, var_ddx = x.var(axis=1), dx.var(axis=1), ddx.var(axis=1)
    mobility = np.sqrt(var_dx / (var_x + 1e-12))
    complexity = np.sqrt(var_ddx / (var_dx + 1e-12)) / (mobility + 1e-12)
    return mobility, complexity


def epoch_features(epochs: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Features for each epoch on its own. epochs: (n, samples) in microvolts."""
    freqs, psd = welch(epochs, fs=SFREQ, nperseg=int(4 * SFREQ), axis=1)
    in_range = (freqs >= 0.5) & (freqs <= 45.0)
    total = np.trapezoid(psd[:, in_range], freqs[in_range], axis=1) + 1e-12

    cols, names = [], []
    band_power = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        bp = np.trapezoid(psd[:, mask], freqs[mask], axis=1)
        band_power[name] = bp
        cols += [np.log10(bp + 1e-12), bp / total]
        names += [f"log_{name}", f"rel_{name}"]

    delta = band_power["delta_lo"] + band_power["delta_hi"]
    ratios = {
        "delta_theta": delta / (band_power["theta"] + 1e-12),
        "theta_alpha": band_power["theta"] / (band_power["alpha"] + 1e-12),
        "alpha_beta": band_power["alpha"] / (band_power["beta"] + 1e-12),
        "slow_fast": (delta + band_power["theta"])
        / (band_power["alpha"] + band_power["beta"] + 1e-12),
    }
    for name, r in ratios.items():
        cols.append(np.log10(r + 1e-12))
        names.append(f"log_ratio_{name}")

    p = psd[:, in_range] / psd[:, in_range].sum(axis=1, keepdims=True)
    f = freqs[in_range]
    cum = np.cumsum(p, axis=1)
    cols += [
        np.log10(total),
        -(p * np.log2(p + 1e-12)).sum(axis=1) / np.log2(p.shape[1]),
        f[np.argmax(cum >= 0.5, axis=1)],
        f[np.argmax(cum >= 0.95, axis=1)],
        f[np.argmax(p, axis=1)],
    ]
    names += ["log_total_power", "spectral_entropy", "sef50", "sef95", "peak_freq"]

    mobility, complexity = _hjorth(epochs)
    zero_cross = (np.diff(np.signbit(epochs), axis=1)).sum(axis=1) / epochs.shape[1]
    cols += [
        np.log10(epochs.std(axis=1) + 1e-12),
        mobility,
        complexity,
        skew(epochs, axis=1),
        kurtosis(epochs, axis=1),
        np.log10(np.ptp(epochs, axis=1) + 1e-12),
        zero_cross,
    ]
    names += ["log_std", "hjorth_mobility", "hjorth_complexity", "skew", "kurtosis",
              "log_ptp", "zero_cross_rate"]
    return np.column_stack(cols).astype(np.float32), names


def add_context(feats: np.ndarray, names: list[str], context: int = CONTEXT):
    """Append features of the `context` previous and next epochs (edge-padded)."""
    n = len(feats)
    padded = np.pad(feats, ((context, context), (0, 0)), mode="edge")
    blocks, all_names = [], []
    for offset in range(-context, context + 1):
        blocks.append(padded[context + offset : context + offset + n])
        tag = "t" if offset == 0 else f"t{offset:+d}"
        all_names += [f"{nm}@{tag}" for nm in names]
    return np.hstack(blocks), all_names


def recording_features(epochs: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Full feature matrix for one recording (epochs must be in time order).

    Features are z-scored within the recording before adding context, which
    removes between-subject amplitude differences (a per-night normalisation
    that is also possible at inference time).
    """
    feats, names = epoch_features(epochs)
    mu, sd = feats.mean(axis=0), feats.std(axis=0) + 1e-6
    normed = (feats - mu) / sd
    raw_ctx, raw_names = add_context(normed, names)
    return np.hstack([feats, raw_ctx]), names + [f"z_{n}" for n in raw_names]
