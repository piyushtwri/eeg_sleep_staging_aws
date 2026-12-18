"""Load Sleep-EDF recordings and cut them into labelled 30-second epochs."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from scipy.signal import resample_poly

from .config import (
    ANNOTATION_MAP,
    CHANNEL,
    EPOCH_SAMPLES,
    EPOCH_SEC,
    PROCESSED_DIR,
    RAW_DIR,
    SFREQ,
    WAKE_EDGE_MIN,
)

_NAME_RE = re.compile(r"SC4(\d{2})(\d)")


@dataclass
class Recording:
    record_id: str  # e.g. "SC4001"
    subject: int
    night: int
    x: np.ndarray  # (n_epochs, EPOCH_SAMPLES) float32, microvolts
    y: np.ndarray  # (n_epochs,) int64, index into STAGES


def find_pairs(raw_dir: Path = RAW_DIR) -> list[tuple[Path, Path]]:
    """Match each PSG file with its hypnogram (they share the first 6 characters)."""
    hyps = {p.name[:6]: p for p in raw_dir.glob("*-Hypnogram.edf")}
    pairs = []
    for psg in sorted(raw_dir.glob("*-PSG.edf")):
        hyp = hyps.get(psg.name[:6])
        if hyp is not None:
            pairs.append((psg, hyp))
    return pairs


def to_epochs(signal_uv: np.ndarray, sfreq: float) -> np.ndarray:
    """Resample a 1-D signal to SFREQ and split it into full 30 s epochs.

    This is the same transform the API applies to uploaded data.
    """
    signal_uv = np.asarray(signal_uv, dtype=np.float64)
    if signal_uv.ndim != 1:
        raise ValueError("expected a 1-D signal")
    if not np.isclose(sfreq, SFREQ):
        from fractions import Fraction

        frac = Fraction(SFREQ / sfreq).limit_denominator(1000)
        signal_uv = resample_poly(signal_uv, frac.numerator, frac.denominator)
    n = len(signal_uv) // EPOCH_SAMPLES
    return signal_uv[: n * EPOCH_SAMPLES].reshape(n, EPOCH_SAMPLES).astype(np.float32)


def load_recording(psg: Path, hyp: Path) -> Recording:
    raw = mne.io.read_raw_edf(psg, include=[CHANNEL], preload=True, verbose="ERROR")
    signal_uv = raw.get_data(picks=CHANNEL)[0] * 1e6
    sfreq = raw.info["sfreq"]
    ann = mne.read_annotations(hyp)

    # Per-epoch labels on a 30 s grid starting at the first annotation.
    t0 = ann.onset[0]
    n_total = int(np.floor((len(signal_uv) / sfreq - t0) / EPOCH_SEC))
    labels = np.full(n_total, -1, dtype=np.int64)
    for onset, duration, desc in zip(ann.onset, ann.duration, ann.description):
        if desc not in ANNOTATION_MAP:
            continue  # movement time and unscored segments stay -1
        start = round((onset - t0) / EPOCH_SEC)
        stop = min(start + round(duration / EPOCH_SEC), n_total)
        labels[start:stop] = ANNOTATION_MAP[desc]

    start_sample = round(t0 * sfreq)
    epochs = to_epochs(signal_uv[start_sample:], sfreq)[:n_total]
    labels = labels[: len(epochs)]

    # Keep WAKE_EDGE_MIN minutes of wake around the sleep period.
    sleep_idx = np.flatnonzero(labels > 0)
    edge = int(WAKE_EDGE_MIN * 60 / EPOCH_SEC)
    lo = max(sleep_idx[0] - edge, 0)
    hi = min(sleep_idx[-1] + edge + 1, len(labels))
    epochs, labels = epochs[lo:hi], labels[lo:hi]

    keep = labels >= 0
    m = _NAME_RE.match(psg.name)
    return Recording(
        record_id=psg.name[:6],
        subject=int(m.group(1)),
        night=int(m.group(2)),
        x=epochs[keep],
        y=labels[keep],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Epoch all recordings to .npz")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(args.raw)
    for psg, hyp in pairs:
        rec = load_recording(psg, hyp)
        np.savez_compressed(
            args.out / f"{rec.record_id}.npz",
            x=rec.x, y=rec.y, subject=rec.subject, night=rec.night,
        )
        counts = np.bincount(rec.y, minlength=5)
        print(f"{rec.record_id}: {len(rec.y)} epochs {counts.tolist()}")
    print(f"processed {len(pairs)} recordings")


if __name__ == "__main__":
    main()
