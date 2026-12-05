"""Differential privacy building blocks: clipping, noise, and an RDP accountant.

Mechanism (client-level, "distributed DP + secure aggregation")
  * every selected node clips its update to L2 norm <= C
  * every node adds Gaussian noise N(0, s^2) with s = sigma*C/sqrt(m_min)
  * the aggregate is (1/m_hat) * sum of contributions, with a FIXED denominator m_hat
    (expected cohort size), so one node changes the aggregate by at most C/m_hat
  * whenever >= m_min nodes contribute, the aggregate's noise std is >= sigma*C/m_hat, i.e. a
    Gaussian mechanism with noise multiplier >= sigma. The aggregator never sees an individual
    (noisy) update because it is encrypted, so only the aggregate is observable.
  * the release gate refuses to publish a round with < m_min contributors.

Accounting: Renyi DP of the Poisson-subsampled Gaussian mechanism (Mironov, Talwar, Zhang 2019,
integer orders), composed over released rounds, converted with the tight conversion of
Balle et al. 2020 (the one used by Opacus).
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_ORDERS = tuple(range(2, 257))


def clip_l2(x: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    """Scale x so that ||x||_2 <= c. Returns (clipped, original_norm)."""
    norm = float(np.linalg.norm(x))
    if norm > c > 0:
        return x * (c / norm), norm
    return x, norm


def gaussian_noise(shape, std: float, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, std, size=shape) if std > 0 else np.zeros(shape)


def _log_binom(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def rdp_sampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP of order ``alpha`` (integer >= 2) of one Poisson-subsampled Gaussian step."""
    if q <= 0:
        return 0.0
    if sigma <= 0:
        return math.inf
    if q >= 1.0:
        return alpha / (2.0 * sigma ** 2)
    terms = [
        _log_binom(alpha, k) + (alpha - k) * math.log1p(-q) + k * math.log(q)
        + (k * k - k) / (2.0 * sigma ** 2)
        for k in range(alpha + 1)
    ]
    return _logsumexp(terms) / (alpha - 1)


def epsilon_from_rdp(rdp_total: dict[int, float], delta: float) -> tuple[float, int]:
    best, best_a = math.inf, 0
    for a, r in rdp_total.items():
        if not math.isfinite(r):
            continue
        eps = r + math.log1p(-1.0 / a) - (math.log(delta) + math.log(a)) / (a - 1)
        if eps < best:
            best, best_a = eps, a
    return max(best, 0.0), best_a


class PrivacyAccountant:
    """Tracks (epsilon, delta) over released rounds of the subsampled Gaussian mechanism."""

    def __init__(self, q: float, noise_multiplier: float, delta: float,
                 orders: tuple[int, ...] = DEFAULT_ORDERS):
        if not (0 < q <= 1):
            raise ValueError("sampling rate q must be in (0, 1]")
        self.q, self.sigma, self.delta = q, noise_multiplier, delta
        self.orders = orders
        self._per_step = {a: rdp_sampled_gaussian(q, noise_multiplier, a) for a in orders}
        self.steps = 0

    def step(self, n: int = 1) -> None:
        self.steps += n

    def epsilon(self, steps: int | None = None) -> float:
        t = self.steps if steps is None else steps
        if t == 0:
            return 0.0
        return epsilon_from_rdp({a: t * r for a, r in self._per_step.items()}, self.delta)[0]

    def epsilon_if_one_more(self) -> float:
        return self.epsilon(self.steps + 1)
