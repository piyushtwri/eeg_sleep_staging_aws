from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field   
from sleepstage import __version__
from sleepstage.data import to_epochs 
from sleepstage.config import MODELS_DIR, EPOCH_SEC, STAGES
from sleepstage.features import recording_features
import lightgbm as lgb
from functools import lru_cache
import numpy as np
import tempfile
from pathlib import Path
import mne


MIN_EPOCHS =10

app = FastAPI(title= "Sleep-Staging API", version=__version__)

class PredictRequest(BaseModel):
    signal: list[float]=Field(..., description="FPz-cz EEG in mirovolts")
    sfreq: float=Field(100, description="samplin frequency")

class PredictResponse(BaseModel):
    model: str
    epoch_sec:float
    n_epochs:int
    stages: list[str]

@lru_cache
def load_lgbm() -> lgb.Booster:
    return lgb.Booster(model_file=str(MODELS_DIR/ "lgbm.txt"))

@app.get("/health")
def health() -> dict:
    models=[p.name for p in MODELS_DIR.glob("*") if p.is_file()]
    return {"status": "ok", "version": __version__, "models_available": models}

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
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"could not read EDF: {exc}")
        if channel not in raw.ch_names:
            raise HTTPException(status_code=422, detail=f"channel {channel!r} not found in the file")
        signal_uv = raw.get_data(picks=channel)[0] * 1e6  # volts -> microvolts
        sfreq = raw.info["sfreq"]
    return stage_epochs(to_epochs(signal_uv, sfreq))
