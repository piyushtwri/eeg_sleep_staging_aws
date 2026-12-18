import numpy as np

from sleepstage.config import EPOCH_SAMPLES, SFREQ
from sleepstage.features import BANDS, CONTEXT, epoch_features, recording_features


def _sine_epochs(freq, n=4):
    t = np.arange(EPOCH_SAMPLES) / SFREQ
    return np.tile(20 * np.sin(2 * np.pi * freq * t), (n, 1)).astype(np.float32)


def test_alpha_sine_has_most_power_in_alpha():
    feats, names = epoch_features(_sine_epochs(10.0))
    rel = {b: feats[0, names.index(f"rel_{b}")] for b in BANDS}
    assert max(rel, key=rel.get) == "alpha"
    assert abs(feats[0, names.index("peak_freq")] - 10.0) < 0.5


def test_recording_features_shape_and_finite():
    x = np.random.default_rng(1).normal(scale=30, size=(20, EPOCH_SAMPLES)).astype(np.float32)
    feats, names = recording_features(x)
    n_base = len(epoch_features(x[:1])[1])
    assert feats.shape == (20, n_base * (2 + 2 * CONTEXT))
    assert len(names) == feats.shape[1]
    assert np.isfinite(feats).all()
