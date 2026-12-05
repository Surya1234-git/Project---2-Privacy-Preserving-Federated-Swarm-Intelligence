"""Single source of truth for an experiment. The aggregator owns it and ships it to nodes."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass

from swarm.crypto import profiles

# Fields the aggregator keeps to itself (an attacker who knows them could game screening).
PRIVATE_FIELDS = ("bft_seed",)


@dataclass
class ExperimentConfig:
    mode: str = "fhe"                 # "plain" (no encryption) | "fhe" (CKKS)
    rounds: int = 15
    participation: float = 0.3        # fraction of registered nodes sampled per round
    min_selected: int = 3
    quorum: float = 0.6               # fraction of selected nodes needed to close a round
    round_timeout_s: float = 90.0
    straggler_grace_s: float = 3.0    # extra wait after quorum is reached
    max_attempts: int = 5
    selection: str = "fixed"          # "fixed" size | "poisson" (forced when DP noise is on)
    # model / training
    input_dim: int = 32
    num_classes: int = 10
    hidden: tuple[int, ...] = (64, 32)
    local_epochs: int = 2
    batch_size: int = 32
    lr: float = 0.05
    prox_mu: float = 0.0              # >0 => FedProx term
    model_seed: int = 1234
    selection_seed: int = 7
    # CKKS
    ckks_profile: str = "precise"     # precise | lean | compact | custom
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: tuple[int, ...] = (60, 40, 40, 60)
    scale_bits: int = 40
    # update protocol
    update_mode: str = "weights"      # "weights" (Week 2) | "delta" (Week 3: sparse/quantised/DP/BFT)
    weighting: str = "samples"        # "samples" (n_k / N) | "uniform" (forced by DP / BFT)
    # --- Week 3: FHE overhead reduction -------------------------------------------------
    sparsity: float = 1.0             # fraction of coordinates sent per round (shared random mask)
    mask_seed: int = 99
    quant_bits: int = 0               # 0 = off; else stochastic b-bit quantisation
    quant_sigmas: float = 4.0         # quantiser range = quant_sigmas * C / sqrt(k)
    error_feedback: bool = True       # carry quantisation/sparsification residual to next round
    # --- Week 3: differential privacy (distributed Gaussian mechanism, client-level) ------
    dp_clip: float = 0.0              # L2 clip C of each node's update; 0 = DP off
    dp_noise_multiplier: float = 0.0  # sigma; aggregate noise std = sigma * C / m_hat
    dp_delta: float = 1e-5
    dp_min_participants: int = 10     # release gate + noise calibration (m_min)
    dp_epsilon_budget: float = 0.0    # 0 = unlimited; else stop training before exceeding it
    # --- Week 3: Byzantine fault tolerance (bucketed screening under encryption) ----------
    bft: bool = False
    bucket_size: int = 3
    validators: int = 5
    flag_margin: float = 1.0          # absolute guard: bucket more than doubles validation loss
    flag_zscore: float = 3.0          # robust anomaly z-score (vs peer buckets) that drops a bucket
    suspicion_window: int = 10
    suspicion_min_obs: int = 5
    suspicion_threshold: float = 3.0  # absolute floor on a node's mean evidence to be banned
    suspicion_ban_z: float = 4.0      # ... and it must be an outlier among all nodes
    screen_timeout_s: float = 60.0
    bft_seed: int = 4242              # PRIVATE (never sent to nodes)
    # orchestration
    expected_nodes: int = 0           # start as soon as this many registered (0 = use grace)
    min_nodes: int = 3
    start_grace_s: float = 5.0

    def __post_init__(self):
        if self.mode not in ("plain", "fhe"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.ckks_profile != "custom":
            self.poly_modulus_degree, self.coeff_mod_bit_sizes, self.scale_bits = \
                profiles.resolve(self.ckks_profile)
        else:
            profiles.check_security(self.poly_modulus_degree, tuple(self.coeff_mod_bit_sizes))
        if not (0.0 < self.sparsity <= 1.0):
            raise ValueError("sparsity must be in (0, 1]")
        if self.quant_bits and not (2 <= self.quant_bits <= 16):
            raise ValueError("quant_bits must be 0 or in [2, 16]")
        if self.dp_noise_multiplier > 0 and self.dp_clip <= 0:
            raise ValueError("DP noise needs a clipping bound: set dp_clip > 0")
        week3 = (self.sparsity < 1.0 or self.quant_bits > 0 or self.dp_clip > 0 or self.bft)
        if week3:
            self.update_mode = "delta"
        if self.update_mode not in ("weights", "delta"):
            raise ValueError(f"unknown update_mode {self.update_mode!r}")
        if self.dp_clip > 0 or self.bft:
            self.weighting = "uniform"  # bounded per-client influence; buckets are unweighted sums
        if self.dp_noise_multiplier > 0:
            self.selection = "poisson"  # the privacy-amplification analysis assumes it
        if self.bft and self.mode == "fhe" and self.bucket_size < 2:
            raise ValueError("bucket_size must be >= 2 in fhe mode: a singleton bucket would hand "
                             "one node's update to the validators in plaintext")
        if self.bft and self.mode == "fhe" and self.ckks_profile == "custom":
            pass
        if self.update_mode == "weights" and self.weighting != "samples":
            raise ValueError("weights mode only supports sample-count weighting")

    # ---- derived -------------------------------------------------------------------------
    @property
    def dims(self) -> list[int]:
        return [self.input_dim, *self.hidden, self.num_classes]

    @property
    def n_params(self) -> int:
        d = self.dims
        return sum(i * o + o for i, o in zip(d[:-1], d[1:], strict=True))

    @property
    def k_values(self) -> int:
        """Number of coordinates transmitted per round in delta mode."""
        return self.n_params if self.sparsity >= 1.0 else max(1, math.ceil(self.sparsity * self.n_params))

    @property
    def dp_enabled(self) -> bool:
        return self.dp_clip > 0

    @property
    def dp_noise_on(self) -> bool:
        return self.dp_clip > 0 and self.dp_noise_multiplier > 0

    def quorum_count(self, n_selected: int) -> int:
        return max(1, math.ceil(self.quorum * n_selected))

    def dp_node_noise_std(self) -> float:
        """Per-node Gaussian std so that the *sum* of >= m_min contributions has std sigma*C."""
        if not self.dp_noise_on:
            return 0.0
        return self.dp_noise_multiplier * self.dp_clip / math.sqrt(max(1, self.dp_min_participants))

    def quant_range(self) -> float:
        """Half-range of the quantiser grid (coordinates are clipped to +-range)."""
        base = self.dp_clip if self.dp_clip > 0 else 1.0
        return min(base, self.quant_sigmas * base / math.sqrt(self.k_values))

    def to_dict(self, public: bool = False) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        d["coeff_mod_bit_sizes"] = list(self.coeff_mod_bit_sizes)
        if public:
            for f in PRIVATE_FIELDS:
                d.pop(f, None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentConfig:
        d = dict(d)
        d["hidden"] = tuple(d.get("hidden", (64, 32)))
        d["coeff_mod_bit_sizes"] = tuple(d.get("coeff_mod_bit_sizes", (60, 40, 40, 60)))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_env(cls, prefix: str = "SWARM_") -> ExperimentConfig:
        base = cls()
        kw: dict = {}
        for name in cls.__dataclass_fields__:
            raw = os.environ.get(prefix + name.upper())
            if raw is None or raw == "":
                continue
            cur = getattr(base, name)
            if isinstance(cur, tuple):
                kw[name] = tuple(int(p) for p in raw.split(","))
            elif isinstance(cur, bool):
                kw[name] = raw.lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                kw[name] = int(raw)
            elif isinstance(cur, float):
                kw[name] = float(raw)
            else:
                kw[name] = raw
        return cls(**kw)
