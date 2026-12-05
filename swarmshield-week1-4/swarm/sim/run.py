"""CLI: python -m swarm.sim.run --shards data/shards --mode both --rounds 20

Week-3 features, e.g.:
  python -m swarm.sim.run --mode fhe --ckks-profile compact --sparsity 0.5 --quant-bits 8 \
      --dp-clip 0.6 --dp-noise 0.8 --bft --malicious 0.15 --attack label_flip --lr 0.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from swarm.config import ExperimentConfig
from swarm.node.attacks import KINDS, AttackSpec
from swarm.sim.engine import run_simulation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="data/shards")
    ap.add_argument("--mode", choices=["plain", "fhe", "both"], default="both")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--participation", type=float, default=0.3)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--prox-mu", type=float, default=0.0)
    ap.add_argument("--no-dropouts", action="store_true")
    ap.add_argument("--ckks-profile", default="precise", choices=["precise", "lean", "compact"])
    ap.add_argument("--sparsity", type=float, default=1.0)
    ap.add_argument("--quant-bits", type=int, default=0)
    ap.add_argument("--dp-clip", type=float, default=0.0)
    ap.add_argument("--dp-noise", type=float, default=0.0, help="noise multiplier sigma")
    ap.add_argument("--dp-min-participants", type=int, default=10)
    ap.add_argument("--dp-epsilon-budget", type=float, default=0.0)
    ap.add_argument("--bft", action="store_true")
    ap.add_argument("--bucket-size", type=int, default=3)
    ap.add_argument("--validators", type=int, default=5)
    ap.add_argument("--malicious", type=float, default=0.0, help="fraction of attacking nodes")
    ap.add_argument("--attack", choices=[k for k in KINDS if k != "none"], default="label_flip")
    ap.add_argument("--attack-boost", type=float, default=3.0)
    ap.add_argument("--out", default="runs/sim")
    a = ap.parse_args()

    modes = ["plain", "fhe"] if a.mode == "both" else [a.mode]
    results = {}
    for m in modes:
        cfg = ExperimentConfig(
            mode=m, rounds=a.rounds, participation=a.participation, local_epochs=a.local_epochs,
            lr=a.lr, prox_mu=a.prox_mu, ckks_profile=a.ckks_profile, sparsity=a.sparsity,
            quant_bits=a.quant_bits, dp_clip=a.dp_clip, dp_noise_multiplier=a.dp_noise,
            dp_min_participants=a.dp_min_participants, dp_epsilon_budget=a.dp_epsilon_budget,
            bft=a.bft, bucket_size=a.bucket_size, validators=a.validators)
        results[m] = run_simulation(
            a.shards, cfg, dropouts=not a.no_dropouts, verbose=True,
            malicious_fraction=a.malicious, attack=AttackSpec(a.attack, a.attack_boost)
            if a.malicious else None)
        s = results[m].summary
        extras = [f"upload {s['upload_MB_per_node_round'] * 1000:.0f} KB/node/round"]
        if s["epsilon"] is not None:
            extras.append(f"epsilon {s['epsilon']:.2f} (delta {cfg.dp_delta})")
        if cfg.bft:
            extras.append(f"banned {len(s['banned'])} (precision {s['ban_precision']}, "
                          f"recall {s['ban_recall']})")
        print(f"[{m}] final acc {results[m].final_acc:.4f} | " + " | ".join(extras))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim_results.json").write_text(json.dumps({k: v.to_dict() for k, v in results.items()},
                                                     indent=2, default=float))
    if len(results) == 2:
        d = abs(results["plain"].final_acc - results["fhe"].final_acc)
        print(f"\nfinal test acc  plain={results['plain'].final_acc:.4f}  "
              f"fhe={results['fhe'].final_acc:.4f}  |diff|={d:.5f}")
    try:
        _plot(results, out / "convergence.png")
    except Exception as exc:
        print(f"[sim] plot skipped: {exc}")


def _plot(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for m, res in results.items():
        ax.plot([h["round"] for h in res.history if "test_acc" in h],
                [h["test_acc"] for h in res.history if "test_acc" in h], marker="o", ms=3, label=m)
    ax.set_xlabel("communication round")
    ax.set_ylabel("global test accuracy")
    ax.set_title("Federated convergence on a non-IID swarm")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
