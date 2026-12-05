"""Byzantine screening that works on *encrypted* updates: bucketing + swarm validation.

The aggregator cannot look inside a ciphertext, so classic detectors (Krum, trimmed mean,
cosine filtering) are impossible. What it CAN do is add ciphertexts. So:

  1. split the round's contributors into random buckets and add each bucket's ciphertexts
     (homomorphic sums; no extra depth, no extra cost: every update lands in exactly one bucket)
  2. a few randomly chosen validator nodes (who hold the key) decrypt the *bucket sums*,
     never an individual update, and score each candidate model on their own local data
  3. buckets that hurt the model - in absolute terms or relative to their peers - are dropped
  4. group-testing bookkeeping: a node that keeps landing in flagged buckets accumulates
     suspicion and is banned once the evidence is statistically strong

Bucket composition is re-drawn every round with a secret seed, so an attacker cannot choose
who they share a bucket with, and honest nodes are only occasionally unlucky.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def make_buckets(ids: list[str], size: int, rng: np.random.Generator) -> list[list[str]]:
    ids = sorted(ids)
    if len(ids) <= size:
        return [ids]
    n_buckets = max(1, len(ids) // size)
    order = [ids[i] for i in rng.permutation(len(ids))]
    return [sorted(order[b::n_buckets]) for b in range(n_buckets)]


def relative_loss_change(base: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """base: (V,) validator losses of the current model; cand: (V, B) with each bucket applied.
    Returns the per-bucket median over validators of the relative loss change."""
    base = np.maximum(np.asarray(base, dtype=np.float64), 1e-6)
    rel = (np.asarray(cand, dtype=np.float64) - base[:, None]) / base[:, None]
    return np.median(rel, axis=0)


def geometry_stats(bucket_means: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-bucket (log norm ratio, cosine) against the coordinate-wise median bucket mean.

    Computed by validators on the *decrypted bucket means* (never on an individual update).
    Needs >= 3 buckets to define a meaningful reference; otherwise returns zeros.
    """
    m = np.array(bucket_means, dtype=np.float64)
    if len(m) < 3:
        return np.zeros(len(m)), np.ones(len(m))
    ref = np.median(m, axis=0)
    norms = np.linalg.norm(m, axis=1) + 1e-12
    med_norm = float(np.median(norms))
    cos = (m @ ref) / (norms * (np.linalg.norm(ref) + 1e-12))
    return np.log(norms / (med_norm + 1e-12)), cos


def _robust_z(x: np.ndarray, floor: float) -> np.ndarray:
    med = float(np.median(x))
    scale = max(1.4826 * float(np.median(np.abs(x - med))), floor)
    return (x - med) / scale


def anomaly_scores(rel: np.ndarray, lognorm: np.ndarray, cos: np.ndarray) -> np.ndarray:
    """One robust anomaly score per bucket, relative to the other buckets of the same round.

    Three independent symptoms of a poisoned bucket, each a one-sided robust z-score:
      * validators' median relative validation-loss change is unusually HIGH
      * its mean update has unusually large norm (boosted / model-replacement attacks)
      * its mean update points away from the coordinate-wise median bucket (cosine unusually LOW)
    The score is the worst of the three. Needs >= 4 buckets, otherwise 0 (no peers to compare).
    """
    n = len(rel)
    if n < 4:
        return np.zeros(n)
    z = np.vstack([_robust_z(np.asarray(rel), 0.05), _robust_z(np.asarray(lognorm), 0.15),
                   -_robust_z(np.asarray(cos), 0.08)])
    return np.clip(z.max(axis=0), -3.0, 12.0)


def flag_buckets(scores: np.ndarray, rel: np.ndarray, zscore: float, margin: float) -> list[bool]:
    """Drop a bucket if its anomaly score exceeds ``zscore`` or it more than (1+margin)-folds the
    validators' loss (absolute guard for rounds where most buckets are poisoned)."""
    scores, rel = np.asarray(scores), np.asarray(rel)
    return [bool(f) for f in ((scores > zscore) | (rel > margin))]


def binom_tail(k: int, n: int, p: float) -> float:
    """P[X >= k] for X ~ Binomial(n, p)."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


@dataclass
class NodeSuspicion:
    obs: deque = field(default_factory=deque)   # anomaly score of every bucket the node was in
    total_obs: int = 0
    total_flags: int = 0
    banned_round: int | None = None


class SuspicionTracker:
    """Group-testing style evidence accumulation (tomography).

    Every contributor inherits the anomaly score of its bucket. A poisoned bucket implicates all
    of its members, but an honest node only occasionally shares a bucket with an attacker while
    an attacker is in a poisoned bucket every time it participates. So the *mean* evidence of an
    attacker stays high while an honest node's regresses to the swarm baseline.

    A node is banned when, with at least ``min_obs`` observations in the window, its mean
    evidence is an outlier among ALL nodes (robust z >= ``ban_z`` vs the swarm median) and above
    an absolute floor ``threshold``. Peer-relative scoring keeps honest-but-unusual non-IID
    nodes from being banned just because the whole swarm is heterogeneous.
    """

    def __init__(self, window: int = 8, min_obs: int = 4, threshold: float = 1.5,
                 ban_z: float = 3.0, flag_level: float = 3.0):
        self.window, self.min_obs, self.threshold = window, min_obs, threshold
        self.ban_z, self.flag_level = ban_z, flag_level
        self.nodes: dict[str, NodeSuspicion] = {}

    def record(self, round_id: int, buckets: list[list[str]], scores: np.ndarray,
               flagged: list[bool]) -> list[str]:
        for members, sc, bad in zip(buckets, scores, flagged, strict=True):
            for n in members:
                s = self.nodes.setdefault(n, NodeSuspicion(obs=deque(maxlen=self.window)))
                s.obs.append(float(sc))
                s.total_obs += 1
                s.total_flags += int(bad)
        means = {n: float(np.mean(s.obs)) for n, s in self.nodes.items()
                 if s.banned_round is None and len(s.obs) >= self.min_obs}
        # reference distribution: every node with enough evidence (incl. already banned ones'
        # history is excluded so a cleaned swarm is not judged against its past attackers)
        if len(means) < 5:
            return []
        vals = np.array(list(means.values()))
        med = float(np.median(vals))
        scale = max(1.4826 * float(np.median(np.abs(vals - med))), 0.25)
        newly = []
        for n, m in means.items():
            if m >= self.threshold and (m - med) / scale >= self.ban_z:
                self.nodes[n].banned_round = round_id
                newly.append(n)
        return sorted(newly)

    def score(self, node: str) -> float:
        s = self.nodes.get(node)
        return float(np.mean(s.obs)) if s and s.obs else 0.0

    def banned(self) -> list[str]:
        return sorted(n for n, s in self.nodes.items() if s.banned_round is not None)

    def snapshot(self) -> dict[str, dict]:
        return {n: {"score": self.score(n), "obs": s.total_obs, "flags": s.total_flags,
                    "banned_round": s.banned_round} for n, s in self.nodes.items()}
