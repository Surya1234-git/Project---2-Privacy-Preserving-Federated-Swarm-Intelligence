"""Empirical membership-inference check (loss-threshold attack, Yeom et al. 2018).

The attacker sees the final global model and a candidate record; samples with LOWER loss are
guessed to be training members. AUC 0.5 = no leakage, 1.0 = perfect. This is a sanity check on
top of the formal (epsilon, delta) bound, never a replacement for it: a low AUC does not prove
privacy, and a stronger attack (shadow models, label-only, per-example calibration) may do better.
"""

from __future__ import annotations

import numpy as np

from swarm.models.mlp import MLP


def per_sample_loss(model: MLP, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = model.logits(x)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y)), y] + 1e-12)


def auc_from_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    """P[score(pos) > score(neg)] with ties counted half (Mann-Whitney U)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_vals = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def membership_auc(model: MLP, members: tuple[np.ndarray, np.ndarray],
                   nonmembers: tuple[np.ndarray, np.ndarray], n: int = 3000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    mx, my = members
    ox, oy = nonmembers
    mi = rng.choice(len(my), size=min(n, len(my)), replace=False)
    oi = rng.choice(len(oy), size=min(n, len(oy)), replace=False)
    lm = per_sample_loss(model, mx[mi], my[mi])
    lo = per_sample_loss(model, ox[oi], oy[oi])
    return auc_from_scores(-lm, -lo)          # lower loss => more likely a member
