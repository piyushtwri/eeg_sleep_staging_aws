import numpy as np
import pytest

from sleepstage.config import EPOCH_SAMPLES, SFREQ
from sleepstage.data import to_epochs


def test_to_epochs_drops_partial_epoch():
    sig = np.random.default_rng(0).normal(size=EPOCH_SAMPLES * 3 + 123)
    ep = to_epochs(sig, SFREQ)
    assert ep.shape == (3, EPOCH_SAMPLES)
    assert ep.dtype == np.float32
    np.testing.assert_allclose(ep[1], sig[EPOCH_SAMPLES : 2 * EPOCH_SAMPLES], rtol=1e-6)


def test_to_epochs_resamples_to_100hz():
    sig = np.zeros(256 * 30 * 2)  # two 30 s epochs at 256 Hz
    assert to_epochs(sig, 256.0).shape == (2, EPOCH_SAMPLES)


def test_to_epochs_rejects_2d():
    with pytest.raises(ValueError):
        to_epochs(np.zeros((2, 10)), SFREQ)
