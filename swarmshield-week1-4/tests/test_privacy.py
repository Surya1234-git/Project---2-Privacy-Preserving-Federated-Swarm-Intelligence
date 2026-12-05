"""Differential-privacy and compression building blocks (privacy-critical: needs review)."""

import math

import numpy as np
import pytest

from swarm.privacy import compression, dp

# Reference values computed independently with Google's `dp_accounting` RdpAccountant
# (PoissonSampledDpEvent(q, GaussianDpEvent(sigma)), orders 2..256, delta given).
REFERENCE = [  # q, sigma, steps, delta, epsilon
    (0.01, 1.1, 1000, 1e-5, 1.7253),
    (0.30, 1.0, 30, 1e-5, 13.9487),
    (0.10, 2.0, 100, 1e-5, 2.5867),
    (0.50, 1.5, 20, 1e-6, 10.3939),
]


@pytest.mark.parametrize("q,sigma,steps,delta,eps", REFERENCE)
def test_accountant_matches_independent_implementation(q, sigma, steps, delta, eps):
    assert dp.PrivacyAccountant(q, sigma, delta).epsilon(steps) == pytest.approx(eps, abs=2e-3)


def test_accountant_matches_google_dp_accounting_live():
    pytest.importorskip("dp_accounting")
    import dp_accounting
    from dp_accounting.rdp import RdpAccountant

    for q, sigma, steps, delta in [(0.2, 0.8, 40, 1e-5), (0.05, 1.3, 300, 1e-6)]:
        g = RdpAccountant(orders=list(range(2, 257)))
        g.compose(dp_accounting.PoissonSampledDpEvent(q, dp_accounting.GaussianDpEvent(sigma)), steps)
        assert dp.PrivacyAccountant(q, sigma, delta).epsilon(steps) == pytest.approx(
            g.get_epsilon(delta), abs=1e-6)


def test_epsilon_monotonicity():
    a = lambda q, s, t: dp.PrivacyAccountant(q, s, 1e-5).epsilon(t)  # noqa: E731
    assert a(0.2, 1.0, 10) < a(0.2, 1.0, 20)          # more rounds -> more privacy loss
    assert a(0.2, 2.0, 20) < a(0.2, 1.0, 20)          # more noise  -> less
    assert a(0.1, 1.0, 20) < a(0.3, 1.0, 20)          # less sampling -> less
    assert dp.PrivacyAccountant(0.2, 1.0, 1e-5).epsilon(0) == 0.0
    acc = dp.PrivacyAccountant(0.2, 1.0, 1e-5)
    acc.step(5)
    assert acc.epsilon_if_one_more() > acc.epsilon()


def test_clip_l2_bounds_norm_and_preserves_direction():
    x = np.array([3.0, 4.0])
    y, n = dp.clip_l2(x, 1.0)
    assert n == pytest.approx(5.0) and np.linalg.norm(y) == pytest.approx(1.0)
    assert np.allclose(y / np.linalg.norm(y), x / 5.0)
    z, _ = dp.clip_l2(np.array([0.3, 0.4]), 1.0)
    assert np.allclose(z, [0.3, 0.4])


def test_distributed_noise_gives_at_least_sigma_c_at_the_aggregate():
    """Sum of m >= m_min node noises must have std >= sigma*C (the calibrated target)."""
    from swarm.config import ExperimentConfig

    cfg = ExperimentConfig(mode="plain", dp_clip=0.6, dp_noise_multiplier=1.3, dp_min_participants=10)
    s = cfg.dp_node_noise_std()
    assert s == pytest.approx(1.3 * 0.6 / math.sqrt(10))
    rng = np.random.default_rng(0)
    for m in (10, 17, 40):
        total = sum(dp.gaussian_noise((200_000,), s, rng) for _ in range(m))
        assert np.std(total) >= 1.3 * 0.6 * 0.995


def test_mask_is_shared_deterministic_and_rotates():
    a = compression.make_mask(1000, 100, 5, 3)
    assert np.array_equal(a, compression.make_mask(1000, 100, 5, 3))
    assert not np.array_equal(a, compression.make_mask(1000, 100, 5, 4))
    assert len(set(a.tolist())) == 100 and a.min() >= 0 and a.max() < 1000
    cover = set()
    for r in range(1, 60):
        cover |= set(compression.make_mask(1000, 100, 5, r).tolist())
    assert len(cover) > 990                      # every coordinate is eventually transmitted
    assert np.array_equal(compression.make_mask(10, 10, 1, 1), np.arange(10))


def test_stochastic_quantiser_is_unbiased_and_bounded():
    rng = np.random.default_rng(1)
    x = np.full(200_000, 0.0123)
    q = compression.stochastic_quantize(x, 4, 0.1, rng)
    assert abs(q.mean() - 0.0123) < 2e-4                     # unbiased
    assert np.all(np.abs(q) <= 0.1 + 1e-12)
    step = compression.quant_step(4, 0.1)
    assert set(np.round((q + 0.1) / step).astype(int)) <= set(range(16))
    big = compression.stochastic_quantize(np.array([5.0, -5.0]), 8, 0.1, rng)
    assert np.allclose(big, [0.1, -0.1])                     # clipped to the range


def test_config_rejects_unsafe_dp_and_derives_protocol():
    from swarm.config import ExperimentConfig

    with pytest.raises(ValueError):
        ExperimentConfig(dp_noise_multiplier=1.0)             # noise without clipping
    c = ExperimentConfig(mode="plain", dp_clip=1.0, dp_noise_multiplier=1.0)
    assert c.update_mode == "delta" and c.weighting == "uniform" and c.selection == "poisson"
    assert "bft_seed" not in c.to_dict(public=True) and "bft_seed" in c.to_dict()
