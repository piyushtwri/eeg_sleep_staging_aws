import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import MIN_EPOCHS, app
from sleepstage.config import EPOCH_SAMPLES, STAGES

client = TestClient(app)  # calls the app directly, no server needed


def fake_eeg(n_epochs: int, seed: int = 0) -> list[float]:
    """Random noise with a realistic EEG amplitude (about 30 microvolts)."""
    rng = np.random.default_rng(seed)
    return rng.normal(scale=30, size=n_epochs * EPOCH_SAMPLES).tolist()


def test_health_lists_models():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert "lgbm.txt" in resp.json()["models_available"]


def test_predict_returns_one_stage_per_epoch():
    resp = client.post("/predict", json={"signal": fake_eeg(20), "sfreq": 100})
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_epochs"] == 20
    assert len(body["stages"]) == 20
    assert set(body["stages"]) <= set(STAGES)


# parametrize = run the same test once per value in the list
@pytest.mark.parametrize("n_samples", [3, EPOCH_SAMPLES * (MIN_EPOCHS - 1)])
def test_predict_rejects_too_short_signal(n_samples):
    resp = client.post("/predict", json={"signal": [0.0] * n_samples})
    assert resp.status_code == 422
    assert "at least" in resp.json()["detail"]


def test_predict_rejects_missing_signal():
    assert client.post("/predict", json={"sfreq": 100}).status_code == 422


def test_predict_resamples_other_rates():
    # 20 epochs recorded at 256 Hz should still give 20 stages
    signal = np.random.default_rng(1).normal(scale=30, size=20 * 30 * 256).tolist()
    resp = client.post("/predict", json={"signal": signal, "sfreq": 256})
    assert resp.status_code == 200
    assert resp.json()["n_epochs"] == 20


def test_predict_edf_rejects_non_edf():
    resp = client.post("/predict/edf", files={"file": ("bad.edf", b"not an edf file")})
    assert resp.status_code == 400