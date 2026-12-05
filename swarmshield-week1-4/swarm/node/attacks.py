"""Adversary models used to test the Byzantine defences (never active unless configured).

  label_flip  DATA poisoning: the node trains on shifted labels (y -> y+1 mod K) and boosts the
              resulting update by `boost` (a standard 'boosted data-poisoning' adversary)
  sign_flip   MODEL poisoning: sends -boost * (honest update)
  scale       MODEL poisoning: sends +boost * (honest update)  (model-replacement style)
  noise       sends Gaussian garbage with the norm of an honest update times `boost`

The attacker acts on its own final (clipped/quantised) values, i.e. it ignores the DP clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("none", "label_flip", "sign_flip", "scale", "noise")


@dataclass(frozen=True)
class AttackSpec:
    kind: str = "none"
    boost: float = 3.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown attack {self.kind!r}; known: {KINDS}")

    @property
    def active(self) -> bool:
        return self.kind != "none"

    def poison_labels(self, y: np.ndarray, num_classes: int) -> np.ndarray:
        return (y + 1) % num_classes if self.kind == "label_flip" else y

    def transform(self, values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.kind in ("none",):
            return values
        if self.kind == "label_flip":
            return self.boost * values
        if self.kind == "sign_flip":
            return -self.boost * values
        if self.kind == "scale":
            return self.boost * values
        norm = float(np.linalg.norm(values)) or 1.0
        z = rng.normal(size=values.shape)
        return self.boost * norm * z / np.linalg.norm(z)


def choose_malicious(node_ids: list[str], fraction: float, seed: int) -> list[str]:
    ids = sorted(node_ids)
    k = int(round(fraction * len(ids)))
    if k <= 0:
        return []
    rng = np.random.default_rng([seed, 31337])
    return sorted(ids[i] for i in rng.choice(len(ids), size=k, replace=False))
