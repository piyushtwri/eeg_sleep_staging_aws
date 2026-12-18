"""Load processed recordings and make the subject-wise train/val/test split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import PROCESSED_DIR, REPORTS_DIR, SEED, TEST_FRACTION, VAL_FRACTION


@dataclass
class Split:
    train: list[int]
    val: list[int]
    test: list[int]


def load_processed(processed_dir: Path = PROCESSED_DIR) -> list[dict]:
    recs = []
    for f in sorted(processed_dir.glob("SC*.npz")):
        d = np.load(f)
        recs.append({"record_id": f.stem, "subject": int(d["subject"]),
                     "night": int(d["night"]), "x": d["x"], "y": d["y"]})
    if not recs:
        raise FileNotFoundError(f"no processed recordings in {processed_dir}")
    return recs


def subject_split(subjects: list[int], seed: int = SEED) -> Split:
    """Split subjects (not epochs or nights) so no person appears in two sets."""
    subs = np.array(sorted(set(subjects)))
    rng = np.random.default_rng(seed)
    rng.shuffle(subs)
    n_test = round(TEST_FRACTION * len(subs))
    n_val = round(VAL_FRACTION * len(subs))
    test, val, train = subs[:n_test], subs[n_test : n_test + n_val], subs[n_test + n_val :]
    return Split(sorted(train.tolist()), sorted(val.tolist()), sorted(test.tolist()))


def save_split(split: Split, path: Path = REPORTS_DIR / "split.json") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.__dict__, indent=2))
