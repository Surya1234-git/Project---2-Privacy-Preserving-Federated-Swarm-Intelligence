import pytest

from swarm.sim.local_network import run_local_network


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["plain", "fhe"])
def test_real_processes_train_over_http(shards, tmp_path, mode):
    s = run_local_network(shards, nodes=8, rounds=3, mode=mode, out=tmp_path / mode,
                          participation=0.75, timeout_s=240)
    assert s["final_global_acc"] is not None and s["final_global_acc"] > 0.2
    evals = [h["eval_acc"] for h in s["history"] if h.get("eval_acc") is not None]
    assert evals[-1] > evals[0]
    if mode == "fhe":
        # every upload was ciphertext-sized (>> a plain float64 vector of the model)
        assert s["bytes_in_total"] > 10 * s["model_params"] * 8


@pytest.mark.integration
def test_week3_stack_over_http_with_attackers(shards30, tmp_path):
    """Encrypted + sparse + quantised + DP-clipped updates, validator screening, label-flippers."""
    from swarm.node.attacks import choose_malicious

    ids = [f"node-{i:04d}" for i in range(1, 31)]
    mal = choose_malicious(ids, 0.1, 7)
    s = run_local_network(
        shards30, nodes=30, rounds=4, mode="fhe", out=tmp_path / "w3", participation=0.7,
        timeout_s=400, malicious={n: ("label_flip", 3.0) for n in mal},
        extra_env={"SWARM_CKKS_PROFILE": "compact", "SWARM_SPARSITY": "0.5", "SWARM_QUANT_BITS": "8",
                   "SWARM_BFT": "1", "SWARM_BUCKET_SIZE": "3", "SWARM_VALIDATORS": "4",
                   "SWARM_LR": "0.1", "SWARM_SCREEN_TIMEOUT_S": "40", "SWARM_ADMIN_TOKEN": "t"})
    rounds = [h for h in s["history"] if h.get("buckets")]
    assert len(rounds) == 4 and all(h["validators"] >= 3 for h in rounds)
    assert s["values_per_update"] == 2261 and s["final_global_acc"] is not None
    ov = s["admin_overview"]
    assert ov["registered"] == 30 and ov["config"]["bft"] and ov["classes"]
    assert sum(n["validated"] for n in ov["nodes"]) == 4 * 4        # 4 validators x 4 rounds
