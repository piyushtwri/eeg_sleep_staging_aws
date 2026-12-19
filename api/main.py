import os
import tempfile
from functools import lru_cache
from pathlib import Path

import boto3
import lightgbm as lgb
import mne
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from sleepstage import __version__
from sleepstage.config import EPOCH_SEC, MODELS_DIR, STAGES
from sleepstage.data import to_epochs
from sleepstage.features import recording_features

MIN_EPOCHS =10

app = FastAPI(title= "Sleep-Staging API", version=__version__)

class PredictRequest(BaseModel):
    signal: list[float]=Field(..., description="Fpz-Cz EEG signal in microvolts")
    sfreq: float=Field(100, description="Sampling rate in Hz")

class PredictResponse(BaseModel):
    model: str
    epoch_sec:float
    n_epochs:int
    stages: list[str]

# If set (e.g. s3://my-bucket/models/v1), model files are downloaded from S3 on
# first use; otherwise they are read from the local models/ folder.
MODEL_S3_URI = os.environ.get("MODEL_S3_URI")


def model_path(name: str) -> Path:
    if not MODEL_S3_URI:
        return MODELS_DIR / name
    bucket, _, prefix = MODEL_S3_URI.removeprefix("s3://").partition("/")
    local = Path(tempfile.gettempdir()) / "models" / name  # /tmp is writable on Lambda
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(bucket, f"{prefix}/{name}", str(local))
    return local


@lru_cache
def load_lgbm() -> lgb.Booster:
    return lgb.Booster(model_file=str(model_path("lgbm.txt")))

@app.get("/health")
def health() -> dict:
    # Local mode: the models/ folder. S3 mode: files downloaded to /tmp so far.
    folder = Path(tempfile.gettempdir()) / "models" if MODEL_S3_URI else MODELS_DIR
    models = sorted(p.name for p in folder.glob("*") if p.is_file())
    return {
        "status": "ok",
        "version": __version__,
        "model_source": MODEL_S3_URI or "local",
        "models_available": models,
    }

def stage_epochs(epochs: np.ndarray) -> PredictResponse:
    """Shared by both endpoints: epochs in, one stage per epoch out."""
    if len(epochs) < MIN_EPOCHS:
        raise HTTPException(
            status_code=422,
            detail=f"need at least {MIN_EPOCHS} full 30 s epochs, got {len(epochs)}",
        )
    features, _ = recording_features(epochs)
    labels = load_lgbm().predict(features).argmax(axis=1)
    return PredictResponse(
        model="lgbm", epoch_sec=EPOCH_SEC, n_epochs=len(labels),
        stages=[STAGES[i] for i in labels],
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    return stage_epochs(to_epochs(np.asarray(req.signal), req.sfreq))


@app.post("/predict/edf", response_model=PredictResponse)
def predict_edf(file: UploadFile, channel: str = "EEG Fpz-Cz") -> PredictResponse:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.edf"
        path.write_bytes(file.file.read())
        try:
            raw = mne.io.read_raw_edf(path, include=[channel], preload=True, verbose="ERROR")
        # MNE raises many different exception types for unreadable files;
        # turn all of them into a clean 400 for the caller.
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"could not read EDF: {exc}") from exc
        if channel not in raw.ch_names:
            raise HTTPException(status_code=422, detail=f"channel {channel!r} not found in the file")
        signal_uv = raw.get_data(picks=channel)[0] * 1e6  # volts -> microvolts
        sfreq = raw.info["sfreq"]
    return stage_epochs(to_epochs(signal_uv, sfreq))
