"""Pure client-side learning logic, shared by the networked EdgeNode and the simulator."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from swarm.config import ExperimentConfig
from swarm.models.mlp import MLP, local_sgd
from swarm.node.attacks import AttackSpec
from swarm.privacy import compression, dp


@dataclass
class Shard:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> Shard:
        d = np.load(path)
        return cls(d["x_train"].astype(np.float64), d["y_train"].astype(np.int64),
                   d["x_val"].astype(np.float64), d["y_val"].astype(np.int64))


def node_crc(node_id: str) -> int:
    return zlib.crc32(node_id.encode())


class LocalTrainer:
    def __init__(self, node_id: str, shard: Shard, cfg: ExperimentConfig,
                 attack: AttackSpec | None = None):
        self.node_id, self.shard, self.cfg = node_id, shard, cfg
        self.crc = node_crc(node_id)
        self.model = MLP(cfg.dims, seed=cfg.model_seed)  # identical init on every node
        self.attack = attack or AttackSpec()
        self.residual = np.zeros(self.model.n_params)    # error-feedback memory
        self._pending_residual: np.ndarray | None = None
        self.version = 0                                  # global model version held locally

    @property
    def n_train(self) -> int:
        return int(len(self.shard.y_train))

    # ------------------------------------------------------------------ global model sync
    def set_global(self, flat: np.ndarray) -> None:
        self.model.set_flat(flat)

    def apply_aggregate(self, values: np.ndarray | None, idx: np.ndarray) -> None:
        """Apply one aggregated (sparse) delta entry of the shared update log."""
        if values is not None:
            self.model.theta[idx] += values
        self.version += 1

    def evaluate_global(self) -> dict:
        loss, acc = self.model.evaluate(self.shard.x_val, self.shard.y_val)
        return {"loss": loss, "acc": acc, "n": int(len(self.shard.y_val))}

    def candidate_loss(self, values: np.ndarray, idx: np.ndarray) -> float:
        """Validation loss of (current model + a candidate aggregated delta)."""
        w = self.model.get_flat()
        w[idx] += values
        probe = MLP(self.cfg.dims, seed=0)
        probe.set_flat(w)
        return probe.evaluate(self.shard.x_val, self.shard.y_val)[0]

    # ------------------------------------------------------------------ local training
    def _sgd(self, round_id: int, anchor: np.ndarray) -> float:
        y = self.attack.poison_labels(self.shard.y_train, self.cfg.num_classes)
        rng = np.random.default_rng([self.crc, round_id])
        return local_sgd(self.model, self.shard.x_train, y, epochs=self.cfg.local_epochs,
                         batch_size=self.cfg.batch_size, lr=self.cfg.lr, rng=rng,
                         prox_mu=self.cfg.prox_mu, anchor=anchor)

    def train(self, round_id: int) -> tuple[np.ndarray, float]:
        """Week-2 protocol: returns the full local weights."""
        anchor = self.model.get_flat()
        loss = self._sgd(round_id, anchor)
        return self.model.get_flat(), loss

    def train_update(self, round_id: int, attempt: int, idx: np.ndarray) -> tuple[np.ndarray, dict]:
        """Delta protocol: clip -> shared-mask sparsify -> quantise -> re-clip -> DP noise.

        Returns the k transmitted values (plaintext, about to be encrypted) and stats. The
        error-feedback residual is staged and only committed by ``commit()`` once the upload is
        known to have been accepted.
        """
        cfg = self.cfg
        w0 = self.model.get_flat()
        loss = self._sgd(round_id, w0)
        u = self.model.get_flat() - w0
        self.model.set_flat(w0)                      # global model unchanged until aggregation
        if cfg.error_feedback:
            u = u + self.residual
        raw_norm = float(np.linalg.norm(u))
        if cfg.dp_clip > 0:
            u, _ = dp.clip_l2(u, cfg.dp_clip)
        v = u[idx]
        if cfg.quant_bits:
            rq = np.random.default_rng([self.crc, round_id, attempt, 55])
            v = compression.stochastic_quantize(v, cfg.quant_bits, cfg.quant_range(), rq)
            if cfg.dp_clip > 0:
                v, _ = dp.clip_l2(v, cfg.dp_clip)    # keeps the L2 sensitivity bound exact
        if cfg.error_feedback and (cfg.sparsity < 1.0 or cfg.quant_bits):
            self._pending_residual = u - compression.scatter(v, idx, len(u))
        else:
            self._pending_residual = np.zeros_like(u)
        if cfg.dp_noise_on:
            rn = np.random.default_rng([self.crc, round_id, attempt, 77])
            v = v + dp.gaussian_noise(v.shape, cfg.dp_node_noise_std(), rn)
        if self.attack.active:
            ra = np.random.default_rng([self.crc, round_id, attempt, 13])
            v = self.attack.transform(v, ra)
        return v, {"train_loss": loss, "raw_norm": raw_norm, "sent_norm": float(np.linalg.norm(v))}

    def commit(self) -> None:
        if self._pending_residual is not None:
            self.residual = self._pending_residual
            self._pending_residual = None
