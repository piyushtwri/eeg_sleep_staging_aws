import numpy as np
import pytest

from sleepstage.cnn import WINDOW, normalise_recording, windows
from sleepstage.config import EPOCH_SAMPLES


def test_windows_centre_epoch_and_padding():
    x = np.arange(3)[:, None] * np.ones((1, EPOCH_SAMPLES), dtype=np.float32)
    w = windows(x)
    assert w.shape == (3, 1, WINDOW)
    first = w[0, 0].reshape(3, EPOCH_SAMPLES)[:, 0]
    np.testing.assert_array_equal(first, [0, 0, 1])  # edge-padded on the left


def test_normalise_recording_unit_scale():
    x = np.random.default_rng(0).normal(scale=50, size=(10, EPOCH_SAMPLES))
    assert abs(normalise_recording(x).std() - 1) < 0.05


def test_model_forward():
    torch = pytest.importorskip("torch")
    from sleepstage.cnn import build_model

    out = build_model()(torch.zeros(2, 1, WINDOW))
    assert out.shape == (2, 5)
