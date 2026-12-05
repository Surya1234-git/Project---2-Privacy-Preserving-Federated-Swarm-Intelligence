"""CKKS parameter profiles + a security / precision budget.

FHE overhead is driven by (a) how many ciphertexts a model needs and (b) how big each one is.
Sparsification attacks (a). Quantisation attacks (b), *indirectly*: a ciphertext is the same
size whatever the plaintext precision, but a quantised update only needs ~b bits of precision,
so a smaller scale -> smaller modulus chain -> smaller polynomial degree can be used.

    profile   N     modulus chain (bits)   scale   levels  bytes/slot  CKKS error (measured)
    precise   8192  60,40,40,60  (200)     2^40    2       ~81         ~1e-8   (Week-2 default)
    lean      8192  60,40,60     (160)     2^40    1       ~57         ~1e-8   (enough for sum-then-scale)
    compact   4096  40,26,40     (106)     2^26    1       ~42         ~1e-4   (pairs with <=8-bit quantisation)

All profiles stay below the HomomorphicEncryption.org 128-bit-security ceiling for log2(q).
"""

from __future__ import annotations

import numpy as np

CKKS_PROFILES: dict[str, tuple[int, tuple[int, ...], int]] = {
    "precise": (8192, (60, 40, 40, 60), 40),
    "lean": (8192, (60, 40, 60), 40),
    "compact": (4096, (40, 26, 40), 26),
}

# HE-standard (classical, ternary secret): max log2(q) for 128-bit security
MAX_LOGQ_128 = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}


class ParameterError(ValueError):
    pass


def check_security(poly_modulus_degree: int, chain: tuple[int, ...]) -> int:
    limit = MAX_LOGQ_128.get(poly_modulus_degree)
    if limit is None:
        raise ParameterError(f"unsupported polynomial degree {poly_modulus_degree}")
    total = sum(chain)
    if total > limit:
        raise ParameterError(f"log2(q)={total} exceeds the 128-bit-security bound {limit} "
                             f"for N={poly_modulus_degree}")
    return total


def resolve(profile: str) -> tuple[int, tuple[int, ...], int]:
    if profile not in CKKS_PROFILES:
        raise ParameterError(f"unknown CKKS profile {profile!r}; known: {sorted(CKKS_PROFILES)}")
    n, chain, scale = CKKS_PROFILES[profile]
    check_security(n, chain)
    return n, chain, scale


def measure_error(poly_modulus_degree: int, chain: tuple[int, ...], scale_bits: int,
                  magnitude: float = 0.02, trials: int = 3, seed: int = 0) -> float:
    """Worst abs error of one aggregation step (scalar-mult + add) at the given data magnitude."""
    import tenseal as ts

    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=poly_modulus_degree,
                     coeff_mod_bit_sizes=list(chain))
    ctx.global_scale = 2.0 ** scale_bits
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        x = rng.normal(0, magnitude, poly_modulus_degree // 2)
        v = ts.ckks_vector(ctx, x.tolist())
        agg = (v + v + v) * (1.0 / 3.0)
        worst = max(worst, float(np.max(np.abs(np.array(agg.decrypt()) - x))))
    return worst


def precision_budget_ok(poly_modulus_degree: int, chain: tuple[int, ...], scale_bits: int,
                        quant_step: float, fraction: float = 0.25) -> tuple[bool, float]:
    """True if the CKKS error is below ``fraction`` of the quantisation step (so quantisation
    noise, not encryption noise, dominates). Returns (ok, measured_error)."""
    err = measure_error(poly_modulus_degree, chain, scale_bits, magnitude=max(quant_step * 20, 1e-3))
    return err <= fraction * quant_step, err
