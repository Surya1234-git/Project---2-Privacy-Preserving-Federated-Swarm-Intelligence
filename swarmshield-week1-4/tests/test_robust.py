import numpy as np
import pytest

from swarm.fl import robust


def test_buckets_partition_everyone_with_min_size():
    ids = [f"n{i}" for i in range(23)]
    b = robust.make_buckets(ids, 3, np.random.default_rng(0))
    assert sorted(x for g in b for x in g) == sorted(ids)
    assert min(len(g) for g in b) >= 3
    assert robust.make_buckets(ids[:2], 3, np.random.default_rng(0)) == [sorted(ids[:2])]
    b2 = robust.make_buckets(ids, 3, np.random.default_rng(1))
    assert b != b2                                            # re-drawn every round


def test_anomaly_scores_flag_the_outlier_bucket_only():
    rel = np.array([-0.05, 0.02, -0.01, 0.03, 0.9, 0.0])
    lognorm = np.array([0.0, 0.1, -0.1, 0.05, 0.8, -0.05])
    cos = np.array([0.5, 0.55, 0.45, 0.5, 0.05, 0.52])
    sc = robust.anomaly_scores(rel, lognorm, cos)
    flags = robust.flag_buckets(sc, rel, 3.0, 1.0)
    assert flags == [False, False, False, False, True, False]
    assert not any(robust.flag_buckets(robust.anomaly_scores(rel[:3], lognorm[:3], cos[:3]),
                                       rel[:3], 3.0, 1.0))   # < 4 buckets: no peers, no flag


def test_absolute_guard_catches_majority_poisoned_rounds():
    rel = np.array([2.5, 2.4, 2.6, 2.5, 2.4])                 # everything doubled loss
    sc = robust.anomaly_scores(rel, np.zeros(5), np.full(5, 0.5))
    assert all(robust.flag_buckets(sc, rel, 3.0, 1.0))


def _simulate_tracker(attackers, n=40, rounds=14, seed=0, bucket=3, noise=1.0):
    rng = np.random.default_rng(seed)
    ids = [f"n{i}" for i in range(n)]
    tr = robust.SuspicionTracker(window=10, min_obs=5, threshold=3.0, ban_z=4.0)
    for r in range(1, rounds + 1):
        cohort = sorted(rng.choice(ids, size=24, replace=False).tolist())
        buckets = robust.make_buckets(cohort, bucket, rng)
        sc = np.array([(8.0 if any(m in attackers for m in b) else 0.0) + rng.normal(0, noise)
                       for b in buckets])
        tr.record(r, buckets, sc, [s > 3.0 for s in sc])
    return tr


def test_tracker_bans_persistent_attackers_not_honest_nodes():
    attackers = {"n1", "n7", "n13", "n20"}
    tr = _simulate_tracker(attackers)
    banned = set(tr.banned())
    assert banned & attackers                                 # catches attackers
    assert len(banned - attackers) <= 1                       # at most a rare collateral
    assert len(banned & attackers) >= len(banned - attackers)


def test_tracker_bans_nobody_in_a_clean_swarm():
    for seed in range(5):
        assert _simulate_tracker(set(), seed=seed).banned() == []


def test_geometry_stats_orientation():
    good = [np.ones(50) * 0.1 + np.random.default_rng(i).normal(0, 0.01, 50) for i in range(5)]
    bad = -3 * np.ones(50) * 0.1
    ln, cos = robust.geometry_stats([*good, bad])
    assert ln[-1] > 0.5 and cos[-1] < 0 and cos[0] > 0.9
    ln2, cos2 = robust.geometry_stats(good[:2])
    assert np.all(ln2 == 0) and np.all(cos2 == 1)


@pytest.mark.parametrize("k,n,p,expected", [(4, 4, 0.4, 0.0256), (0, 5, 0.3, 1.0)])
def test_binom_tail(k, n, p, expected):
    assert robust.binom_tail(k, n, p) == pytest.approx(expected)
