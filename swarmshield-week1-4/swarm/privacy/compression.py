"""Update compression that is *compatible with homomorphic aggregation*.

Why not top-k? Top-k picks different coordinates on every node, but CKKS aggregation adds
ciphertexts slot by slot, so every node must send the *same* coordinates in the same slots
(otherwise the aggregator would need the indices, which leaks which weights matter to whom).

Shared-mask random-k: all nodes derive the coordinate set from (mask_seed, round), a value the
aggregator does not need. Every coordinate is covered in expectation, and error feedback
(the residual of what was not sent) makes the scheme converge like the dense one.

Stochastic quantisation is unbiased: E[q(x)] = x.
"""

from __future__ import annotations

import numpy as np


def make_mask(n_params: int, k: int, mask_seed: int, round_id: int) -> np.ndarray:
    """Sorted coordinate indices shared by every node for this round."""
    if k >= n_params:
        return np.arange(n_params)
    rng = np.random.default_rng([mask_seed, round_id])
    return np.sort(rng.choice(n_params, size=k, replace=False))


def scatter(values: np.ndarray, idx: np.ndarray, n_params: int) -> np.ndarray:
    out = np.zeros(n_params, dtype=np.float64)
    out[idx] = values
    return out


def stochastic_quantize(x: np.ndarray, bits: int, half_range: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Clip to [-R, R], then round stochastically onto a uniform 2^bits-level grid.

    Returns the *dequantised* float values (what gets encrypted); the grid step is
    ``quant_step(bits, R)``. Unbiased for values inside the range.
    """
    levels = (1 << bits) - 1
    step = 2.0 * half_range / levels
    y = (np.clip(x, -half_range, half_range) + half_range) / step
    lo = np.floor(y)
    q = lo + (rng.random(y.shape) < (y - lo))
    return q * step - half_range


def quant_step(bits: int, half_range: float) -> float:
    return 2.0 * half_range / ((1 << bits) - 1)
