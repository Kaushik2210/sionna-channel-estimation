"""Checks on the link, the estimators and the trained model.

Sionna takes a few seconds to import and build a link, so the links are
shared module-wide fixtures.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sionna.phy import config  # noqa: E402
from sionna.phy.nr import PUSCHReceiver  # noqa: E402

from nce.estimators import (NeuralChannelEstimator, NeuralEstimator,  # noqa: E402
                            channel_covariances, lmmse_estimator, load_model)
from nce.system import Link, doppler_hz, grid, nmse_db, snr_to_no  # noqa: E402

MODEL = ROOT / "results" / "neural_estimator.pt"


@pytest.fixture(scope="module")
def slow_link():
    config.seed = 3
    return Link(3)


@pytest.fixture(scope="module")
def fast_link():
    config.seed = 4
    return Link(300)


def test_doppler_matches_formula():
    # 300 km/h at 3.5 GHz: 83.3 m/s * 3.5e9 / 3e8 = 972 Hz
    assert doppler_hz(300) == pytest.approx(972.2, abs=0.1)


def test_snr_to_no_scalar_and_vector():
    assert torch.allclose(snr_to_no(10.0, 3), torch.full((3,), 0.1))
    assert torch.allclose(snr_to_no(torch.tensor([0.0, 20.0]), 2), torch.tensor([1.0, 0.01]))


def test_batch_shapes(slow_link):
    d = slow_link.batch(4, 10.0)
    t, s = slow_link.grid_shape
    assert (t, s) == (14, 144)
    assert grid(d["h"]).shape == (4, t, s)
    assert d["h_ls"].shape == d["h"].shape
    assert d["no"].shape == (4,)


def test_channel_is_normalised(slow_link):
    d = slow_link.batch(64, 30.0)
    assert float(grid(d["h"]).abs().pow(2).mean()) == pytest.approx(1.0, rel=0.15)


def test_ls_error_drops_with_snr(slow_link):
    lo = slow_link.batch(64, 0.0)
    hi = slow_link.batch(64, 20.0)
    assert nmse_db(hi["h_ls"], hi["h"]) < nmse_db(lo["h_ls"], lo["h"]) - 8


def test_covariances_have_unit_diagonal(slow_link):
    cov_t, cov_f = channel_covariances(slow_link, num_samples=128, batch_size=64)
    assert cov_t.shape == (14, 14) and cov_f.shape == (144, 144)
    assert float(cov_f.diagonal().real.mean()) == pytest.approx(1.0, rel=0.05)
    # Hermitian
    assert torch.allclose(cov_f, cov_f.conj().T, atol=1e-5)


def test_time_correlation_falls_with_speed(slow_link, fast_link):
    ct_slow, _ = channel_covariances(slow_link, num_samples=128, batch_size=64)
    ct_fast, _ = channel_covariances(fast_link, num_samples=128, batch_size=64)
    assert abs(ct_fast[0, 13]) < abs(ct_slow[0, 13])


def test_lmmse_beats_ls(slow_link):
    lm = lmmse_estimator(slow_link, num_samples=256)
    d = slow_link.batch(32, 5.0)
    h_lm, err = lm(d["y"], d["no"])
    assert h_lm.shape == d["h"].shape and err.shape == d["h"].shape
    assert nmse_db(h_lm, d["h"]) < nmse_db(d["h_ls"], d["h"]) - 2


def test_untrained_network_is_exactly_ls(fast_link):
    est = NeuralChannelEstimator(NeuralEstimator(), fast_link)
    d = fast_link.batch(8, 10.0)
    h_hat, err = est(d["y"], d["no"])
    assert torch.allclose(h_hat, d["h_ls"], atol=1e-6)
    assert err.shape == h_hat.shape and bool((err > 0).all())


def test_error_variance_interpolates_in_db():
    m = NeuralEstimator()
    m.calib_snr_db = torch.tensor([0.0, 20.0])
    m.calib_mse = torch.tensor([1e-1, 1e-3])
    ev = m.error_variance(snr_to_no(torch.tensor([0.0, 10.0, 20.0, 40.0]), 4))
    assert torch.allclose(ev, torch.tensor([1e-1, 1e-2, 1e-3, 1e-3]), rtol=1e-4)


def test_neural_plugs_into_pusch_receiver(fast_link):
    rx = PUSCHReceiver(fast_link.tx, channel_estimator=NeuralChannelEstimator(NeuralEstimator(),
                                                                               fast_link))
    d = fast_link.batch(4, 25.0)
    b_hat = rx(d["y"], d["no"])
    assert b_hat.shape == d["b"].shape


@pytest.mark.skipif(not MODEL.exists(), reason="run train.py first")
def test_trained_model_beats_ls_at_high_speed(fast_link):
    est = NeuralChannelEstimator(load_model(MODEL), fast_link)
    d = fast_link.batch(64, 10.0)
    h_nn, _ = est(d["y"], d["no"])
    assert nmse_db(h_nn, d["h"]) < nmse_db(d["h_ls"], d["h"]) - 1


def test_load_model_infers_architecture(tmp_path):
    m = NeuralEstimator(channels=16, blocks=2)
    torch.save(m.state_dict(), tmp_path / "m.pt")
    loaded = load_model(tmp_path / "m.pt")
    assert loaded.inp[0].weight.shape[0] == 16
    assert len(loaded.body) == 2
