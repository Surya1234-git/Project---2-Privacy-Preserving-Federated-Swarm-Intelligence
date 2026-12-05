"""System-level behaviour of the Week-3 features (compression, DP, Byzantine screening)."""

import numpy as np
import pytest

from swarm.config import ExperimentConfig as Cfg
from swarm.node.attacks import AttackSpec
from swarm.sim.engine import run_simulation


def test_delta_protocol_is_equivalent_to_weights_protocol(shards):
    a = run_simulation(shards, Cfg(mode="plain", rounds=5, participation=0.6), keep_weights=True)
    b = run_simulation(shards, Cfg(mode="plain", rounds=5, participation=0.6, update_mode="delta"),
                       keep_weights=True)
    assert max(np.max(np.abs(x - y)) for x, y in zip(a.global_weights, b.global_weights,
                                                     strict=True)) < 1e-9


def test_encrypted_sparse_quantised_matches_plain_sparse_quantised(shards):
    kw = dict(rounds=4, participation=0.6, sparsity=0.5, quant_bits=8, ckks_profile="compact")
    p = run_simulation(shards, Cfg(mode="plain", **kw), keep_weights=True)
    f = run_simulation(shards, Cfg(mode="fhe", **kw), keep_weights=True)
    assert max(np.max(np.abs(x - y)) for x, y in zip(p.global_weights, f.global_weights,
                                                     strict=True)) < 5e-3
    assert abs(p.final_acc - f.final_acc) < 0.03


def test_compression_really_shrinks_ciphertext_traffic(shards):
    full = run_simulation(shards, Cfg(mode="fhe", rounds=2, participation=0.6, update_mode="delta"))
    lean = run_simulation(shards, Cfg(mode="fhe", rounds=2, participation=0.6,
                                      ckks_profile="compact", sparsity=0.5, quant_bits=8))
    assert lean.summary["upload_MB_per_node_round"] < 0.5 * full.summary["upload_MB_per_node_round"]


def test_error_feedback_helps_sparse_training(shards):
    kw = dict(mode="plain", rounds=12, participation=0.6, sparsity=0.2, lr=0.1)
    with_ef = run_simulation(shards, Cfg(error_feedback=True, **kw))
    without = run_simulation(shards, Cfg(error_feedback=False, **kw))
    assert with_ef.final_acc > without.final_acc


def test_dp_accounting_and_clipping_in_the_loop(shards):
    cfg = Cfg(mode="plain", rounds=6, participation=0.6, dp_clip=0.6, dp_noise_multiplier=1.0,
              dp_min_participants=3, lr=0.1, quorum=0.4, max_attempts=40)
    r = run_simulation(shards, cfg)
    eps = [h["epsilon"] for h in r.history if "epsilon" in h]
    assert len(eps) == 6 and all(b > a for a, b in zip(eps, eps[1:], strict=False))
    assert r.summary["epsilon"] == pytest.approx(eps[-1])
    clip_only = run_simulation(shards, Cfg(mode="plain", rounds=4, participation=0.6, dp_clip=0.6,
                                           dp_min_participants=3))
    assert all(h["mean_sent_norm"] <= 0.6 + 1e-9 for h in clip_only.history[1:])  # L2 bound holds
    assert any(h["mean_sent_norm"] > 5 for h in r.history[1:])   # with noise on, the norm is noise-dominated


def test_privacy_budget_stops_training(shards):
    cfg = Cfg(mode="plain", rounds=30, participation=0.6, dp_clip=0.6, dp_noise_multiplier=1.0,
              dp_min_participants=3, dp_epsilon_budget=5.0, quorum=0.4, max_attempts=40)
    r = run_simulation(shards, cfg)
    assert r.history[-1].get("stopped") == "privacy budget exhausted"
    assert r.summary["epsilon"] <= 5.0
    assert len(r.history) < 31


def test_release_gate_skips_rounds_below_min_cohort(shards):
    cfg = Cfg(mode="plain", rounds=3, participation=0.5, dp_clip=0.6, dp_noise_multiplier=1.0,
              dp_min_participants=3, bft=True, bucket_size=2, validators=3, flag_zscore=-50.0,
              quorum=0.4, max_attempts=40)
    r = run_simulation(shards, cfg)           # every bucket flagged -> nothing may be released
    assert r.summary["released_rounds"] == 0 and r.summary["skipped_rounds"] == 3
    assert r.summary["epsilon"] == 0.0        # unreleased rounds cost no privacy budget


def test_byzantine_screening_recovers_accuracy_under_label_flip(shards30):
    base = dict(mode="plain", rounds=15, lr=0.1, participation=0.6)
    gains = []
    for seed in (7, 8):
        atk = AttackSpec("label_flip", 3.0)
        undefended = run_simulation(shards30, Cfg(update_mode="delta", weighting="uniform",
                                                  selection_seed=seed, **base),
                                    malicious_fraction=0.2, attack=atk)
        defended = run_simulation(shards30, Cfg(bft=True, selection_seed=seed, **base),
                                  malicious_fraction=0.2, attack=atk)
        gains.append(defended.final_acc - undefended.final_acc)
        assert defended.summary["ban_precision"] in (None, 1.0) or \
            defended.summary["ban_precision"] >= 0.5
        assert defended.summary["bucket_false_positive_rate"] < 0.15
    assert min(gains) > 0.05, gains


def test_clean_swarm_is_not_harmed_by_screening(shards30):
    base = dict(mode="plain", rounds=15, lr=0.1, participation=0.6, selection_seed=7)
    off = run_simulation(shards30, Cfg(update_mode="delta", weighting="uniform", **base))
    on = run_simulation(shards30, Cfg(bft=True, **base))
    assert on.final_acc > off.final_acc - 0.04
    assert on.summary["banned"] == []


def test_encrypted_screening_works_end_to_end(shards30):
    cfg = Cfg(mode="fhe", rounds=3, lr=0.1, participation=0.6, bft=True, ckks_profile="lean",
              bucket_size=3, validators=4)
    r = run_simulation(shards30, cfg, malicious_fraction=0.2, attack=AttackSpec("sign_flip", 3.0))
    assert r.summary["released_rounds"] + r.summary["skipped_rounds"] == 3
    assert any(h.get("buckets") for h in r.history[1:])
