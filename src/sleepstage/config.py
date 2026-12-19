"""Project-wide constants."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "sleep-cassette"
PROCESSED_DIR = DATA_DIR / "processed"
# MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = Path(os.environ.get("SLEEPSTAGE_MODELS_DIR", ROOT / "models"))
# PhysioNet's official open-data mirror on AWS (same files as physionet.org).
MIRROR_URL = "https://physionet-open.s3.amazonaws.com"
MIRROR_PREFIX = "sleep-edfx/1.0.0/sleep-cassette/"

CHANNEL = "EEG Fpz-Cz"
SFREQ = 100.0  # Hz, native rate of Fpz-Cz in Sleep-EDF
EPOCH_SEC = 30.0
EPOCH_SAMPLES = int(SFREQ * EPOCH_SEC)

STAGES = ["W", "N1", "N2", "N3", "REM"]
# R&K annotations -> AASM-style 5 classes (S3 and S4 merged into N3).
ANNOTATION_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
# Keep at most this much wake before the first and after the last sleep epoch.
WAKE_EDGE_MIN = 30

SEED = 42
TEST_FRACTION = 0.2
VAL_FRACTION = 0.1
