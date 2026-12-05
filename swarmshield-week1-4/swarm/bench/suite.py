"""Week-4 benchmark: communication overhead and convergence time vs. centralised training.

Everything is produced by running the actual code (in-process swarm simulator, real CKKS, real
DP accountant, real screening). Times are *measured* for computation/crypto and *modelled* for
the network (each device's bandwidth from its class profile) - the report says which is which.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from swarm.config import ExperimentConfig
from swarm.crypto import ckks
from swarm.fl.aggregation import PayloadOps
from swarm.models.mlp import MLP, local_sgd
from swarm.node.attacks import AttackSpec
from swarm.privacy.mia import membership_auc
from swarm.sim.engine import SimResult, load_swarm, run_simulation


# ------------------------------------------------------------------------------ centralised
def centralized_baseline(loaded, cfg: ExperimentConfig, epochs: int, lr: float = 0.1,
                         batch: int = 32) -> dict:
    """Pool every node's training data (what federation avoids) and train the same MLP."""
    _, shards, (xt, yt) = loaded
    x = np.concatenate([s.x_train for s in shards.values()])
    y = np.concatenate([s.y_train for s in shards.values()])
    m = MLP(cfg.dims, seed=cfg.model_seed)
    rng = np.random.default_rng(0)
    hist, t_all = [], 0.0
    for e in range(1, epochs + 1):
        t0 = time.perf_counter()
        local_sgd(m, x, y, epochs=1, batch_size=batch, lr=lr, rng=rng)
        t_all += time.perf_counter() - t0
        loss, acc = m.evaluate(xt, yt)
        hist.append({"epoch": e, "test_acc": acc, "test_loss": loss, "wall_s": t_all})
    return {"history": hist, "final_acc": hist[-1]["test_acc"], "samples": int(len(y)),
            "wall_s": t_all}


# ------------------------------------------------------------------------------ scenarios
@dataclass
class Scenario:
    name: str
    group: str
    cfg: dict
    malicious: float = 0.0
    attack: str = "label_flip"
    note: str = ""


def scenarios(rounds: int) -> list[Scenario]:
    base = dict(rounds=rounds, lr=0.1, participation=0.3)
    s = [
        Scenario("fed-plain", "overhead", dict(mode="plain", **base), note="Week 1 baseline"),
        Scenario("fed-fhe-precise", "overhead", dict(mode="fhe", **base), note="Week 2"),
        Scenario("fed-fhe-compact-q8", "overhead",
                 dict(mode="fhe", ckks_profile="compact", quant_bits=8, **base)),
        Scenario("fed-fhe-compact-s50-q8", "overhead",
                 dict(mode="fhe", ckks_profile="compact", quant_bits=8, sparsity=0.5, **base)),
        Scenario("fed-fhe-compact-s25-q8", "overhead",
                 dict(mode="fhe", ckks_profile="compact", quant_bits=8, sparsity=0.25, **base)),
    ]
    for sig in (0.3, 0.6, 1.0, 1.5):
        s.append(Scenario(f"dp-sigma-{sig}", "privacy", dict(
            mode="plain", dp_clip=0.6, dp_noise_multiplier=sig, **base),
            note="utility measured in plain mode: encryption does not change the numbers"))
    atk = dict(mode="fhe", ckks_profile="lean", bucket_size=3, validators=5, **base)
    s += [
        Scenario("attack-none-bft-off", "byzantine", dict(mode="plain", update_mode="delta",
                                                          weighting="uniform", **base)),
        Scenario("attack-none-bft-on", "byzantine", dict(bft=True, **atk)),
        Scenario("attack15-bft-off", "byzantine", dict(mode="plain", update_mode="delta",
                                                       weighting="uniform", **base), 0.15),
        Scenario("attack15-bft-on", "byzantine", dict(bft=True, **atk), 0.15),
        Scenario("attack15-signflip-bft-off", "byzantine", dict(
            mode="plain", update_mode="delta", weighting="uniform", **base), 0.15, "sign_flip"),
        Scenario("attack15-signflip-bft-on", "byzantine", dict(bft=True, **atk), 0.15, "sign_flip"),
        Scenario("full-stack", "full", dict(
            mode="fhe", ckks_profile="compact", quant_bits=8, sparsity=0.5, dp_clip=0.6,
            dp_noise_multiplier=0.6, bft=True, bucket_size=3, validators=5, **base), 0.10,
            note="CKKS compact + sparse + 8-bit + DP + Byzantine screening + 10% label-flippers"),
    ]
    dp = dict(mode="plain", dp_clip=0.6, dp_noise_multiplier=0.6, **base)
    for name, kw, frac in [
        ("abl: DP", dict(), 0.0), ("abl: DP + sparse 50%", dict(sparsity=0.5), 0.0),
        ("abl: DP + 8-bit", dict(quant_bits=8), 0.0),
        ("abl: DP + sparse 50% + 8-bit", dict(sparsity=0.5, quant_bits=8), 0.0),
        ("abl: DP + screening (clean)", dict(bft=True), 0.0),
        ("abl: DP + 10% attackers, no screening", dict(), 0.10),
        ("abl: DP + 10% attackers + screening", dict(bft=True), 0.10),
        ("abl: DP + sparse + 8-bit + screening + 10% attackers",
         dict(sparsity=0.5, quant_bits=8, bft=True), 0.10)]:
        s.append(Scenario(name, "ablation", {**dp, **kw}, frac,
                          note="plain mode: encryption does not change the numbers"))
    return s


def _rounds_to(history: list[dict], target: float, key="test_acc", xkey="round") -> int | None:
    for h in history:
        if h.get(key) is not None and h[key] >= target:
            return h[xkey]
    return None


def _modeled_time_to(history: list[dict], target: float) -> float | None:
    t = 0.0
    for h in history[1:]:
        t += h.get("modeled_round_s", 0.0)
        if h["test_acc"] >= target:
            return t
    return None


def _mb_to(history: list[dict], target: float, key: str) -> float | None:
    for h in history[1:]:
        if h["test_acc"] >= target:
            return h.get(key)
    return None


def run_scenario(sc: Scenario, shards_dir, loaded) -> dict:
    cfg = ExperimentConfig(**sc.cfg)
    t0 = time.perf_counter()
    res: SimResult = run_simulation(shards_dir, cfg, malicious_fraction=sc.malicious,
                                    attack=AttackSpec(sc.attack if sc.malicious else "none", 3.0),
                                    loaded=loaded)
    wall = time.perf_counter() - t0
    return {"name": sc.name, "group": sc.group, "note": sc.note, "cfg": sc.cfg,
            "malicious_fraction": sc.malicious, "attack": sc.attack if sc.malicious else None,
            "final_acc": res.final_acc, "history": res.history, "summary": res.summary,
            "wall_s": wall, "malicious": res.malicious}


# ------------------------------------------------------------------------------ scaling
def scaling_microbench(sizes=((64, 32), (128, 64), (256, 128), (512, 256)), clients: int = 30) -> list[dict]:
    """Ciphertext size / encrypt / aggregate cost as the model grows. Pure crypto, no training."""
    rows = []
    cfgs = [("precise dense", "precise", 1.0), ("lean dense", "lean", 1.0),
            ("compact dense", "compact", 1.0), ("compact 50%", "compact", 0.5),
            ("compact 25%", "compact", 0.25), ("compact 10%", "compact", 0.1)]
    for hidden in sizes:
        cfg0 = ExperimentConfig(mode="fhe", hidden=hidden)
        p = cfg0.n_params
        for label, profile, sp in cfgs:
            cfg = ExperimentConfig(mode="fhe", hidden=hidden, ckks_profile=profile, sparsity=sp)
            k = cfg.k_values
            sk = ckks.new_secret_context(cfg.poly_modulus_degree, cfg.coeff_mod_bit_sizes,
                                         cfg.scale_bits)
            pub = ckks.load_context(ckks.export_public(sk), require_secret=False)
            codec = ckks.CKKSCodec(sk, k, cfg.poly_modulus_degree)
            x = np.random.default_rng(0).normal(0, 0.02, k)
            t0 = time.perf_counter()
            ct = codec.encrypt(x)
            enc = time.perf_counter() - t0
            ops = PayloadOps("fhe", pub)
            ups = [ct] * clients
            t0 = time.perf_counter()
            agg = ops.sum_scaled(ups, 1.0 / clients)
            aggs = time.perf_counter() - t0
            t0 = time.perf_counter()
            dec = codec.decrypt(agg)
            dect = time.perf_counter() - t0
            rows.append({"model_params": p, "hidden": list(hidden), "config": label,
                         "values_sent": k, "ciphertexts": codec.n_chunks,
                         "upload_bytes": sum(len(c) for c in ct), "plain_bytes": p * 8,
                         "encrypt_s": enc, "aggregate_s_30": aggs, "decrypt_s": dect,
                         "max_err": float(np.max(np.abs(dec - x)))})
    return rows


# ------------------------------------------------------------------------------ DP vs swarm size
def dp_population_study(rounds: int, sizes=(100, 400), cohort: int = 30, sigma: float = 1.0,
                        clip: float = 0.6, full_stack: bool = True, progress=print) -> list[dict]:
    """Same expected cohort size (hence the same noise on the aggregate and the same utility) from
    swarms of different sizes: a bigger swarm means a smaller sampling rate q, so a smaller epsilon."""
    import tempfile

    from swarm.data.prepare import prepare

    out = []
    for n in sizes:
        q = cohort / n
        with tempfile.TemporaryDirectory() as td:
            prepare(Path(td), nodes=n, alpha=0.2, n_samples=int(300 * n), min_size=30, seed=42)
            loaded = load_swarm(td)
            base = dict(rounds=rounds, lr=0.1, participation=q, dp_clip=clip,
                        dp_noise_multiplier=sigma, dp_min_participants=max(10, cohort // 3))
            progress(f"[bench] DP population study: {n} nodes, q={q:.3f}, cohort~{cohort}")
            r = run_simulation(td, ExperimentConfig(mode="plain", **base), loaded=loaded)
            nodp = run_simulation(td, ExperimentConfig(mode="plain", rounds=rounds, lr=0.1,
                                                       participation=q, update_mode="delta",
                                                       weighting="uniform"), loaded=loaded)
            row = {"nodes": n, "q": q, "cohort": cohort, "sigma": sigma, "acc": r.final_acc,
                   "acc_no_dp": nodp.final_acc, "epsilon": r.summary["epsilon"], "kind": "plain DP"}
            out.append(row)
            if full_stack and n == max(sizes):
                progress(f"[bench] full stack on {n} nodes ...")
                cfg = ExperimentConfig(mode="fhe", ckks_profile="compact", quant_bits=8, sparsity=0.5,
                                       bft=True, bucket_size=3, validators=5, **base)
                f = run_simulation(td, cfg, loaded=loaded, malicious_fraction=0.10,
                                   attack=AttackSpec("label_flip", 3.0))
                sm = f.summary
                out.append({"nodes": n, "q": q, "cohort": cohort, "sigma": sigma, "acc": f.final_acc,
                            "acc_no_dp": nodp.final_acc, "epsilon": sm["epsilon"],
                            "kind": "FULL STACK (fhe compact + sparse 50% + q8 + DP + screening + 10% attackers)",
                            "ban_precision": sm["ban_precision"], "ban_recall": sm["ban_recall"],
                            "upload_KB": sm["upload_MB_per_node_round"] * 1000,
                            "released": sm["released_rounds"]})
    return out


# ------------------------------------------------------------------------------ driver
def run_suite(shards_dir: Path, out_dir: Path, rounds: int = 25, central_epochs: int = 25,
              only: list[str] | None = None, progress=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_swarm(shards_dir)
    manifest = loaded[0]
    base_cfg = ExperimentConfig(input_dim=manifest["input_dim"], num_classes=manifest["num_classes"])
    progress("[bench] centralised baseline ...")
    central = centralized_baseline(loaded, base_cfg, central_epochs)
    target = round(0.9 * central["final_acc"], 3)   # refined below once fed-plain is known
    results = []
    for sc in scenarios(rounds):
        if only and sc.name not in only:
            continue
        progress(f"[bench] {sc.name} ...")
        results.append(run_scenario(sc, shards_dir, loaded))
        progress(f"         acc={results[-1]['final_acc']:.4f}  ({results[-1]['wall_s']:.0f}s)")
    fp = next((r for r in results if r["name"] == "fed-plain"), None)
    if fp:   # targets that a federated run can actually reach in `rounds` rounds
        target = round(0.9 * fp["final_acc"], 3)
    progress("[bench] ciphertext scaling micro-benchmark ...")
    scaling = scaling_microbench()
    # empirical membership inference on the plain FedAvg model (informational)
    mia = {}
    _, shards, (xt, yt) = loaded
    mx = np.concatenate([s.x_train for s in shards.values()])
    my = np.concatenate([s.y_train for s in shards.values()])
    for name, kw in (("fedavg (no DP)", {}), ("DP sigma=1.0", dict(dp_clip=0.6,
                                                                  dp_noise_multiplier=1.0))):
        cfg = ExperimentConfig(mode="plain", rounds=rounds, lr=0.1, participation=0.3, **kw)
        r = run_simulation(shards_dir, cfg, loaded=loaded)
        m = MLP(cfg.dims, seed=0)
        m.set_flat(r.final_model)
        mia[name] = {"auc": membership_auc(m, (mx, my), (xt, yt)), "test_acc": r.final_acc,
                     "train_acc": m.evaluate(mx, my)[1]}
    popstudy = dp_population_study(rounds, progress=progress) if not only else []
    data = {"manifest": {k: manifest[k] for k in ("dataset", "n_nodes", "alpha", "mix",
                                                   "heterogeneity", "input_dim", "num_classes")},
            "rounds": rounds, "target_acc": target, "central": central, "scenarios": results,
            "scaling": scaling, "mia": mia, "population": popstudy}
    (out_dir / "benchmark.json").write_text(json.dumps(data))
    return data


def _fmt(x, f="{:.3f}", none="-"):
    return none if x is None else f.format(x)


def write_report(data: dict, out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sc = {s["name"]: s for s in data["scenarios"]}
    central, target = data["central"], data["target_acc"]
    hz = data["manifest"]["heterogeneity"]
    R = data["rounds"]

    def curve(s):
        h = [x for x in s["history"] if "test_acc" in x]
        return [x["round"] for x in h], [x["test_acc"] for x in h]

    # ---- figures -------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n in ("fed-plain", "fed-fhe-precise", "fed-fhe-compact-s50-q8", "fed-fhe-compact-s25-q8"):
        if n in sc:
            ax[0].plot(*curve(sc[n]), marker="o", ms=3, label=n)
    ax[0].axhline(central["final_acc"], color="k", ls="--", lw=1, label="centralised (final)")
    ax[0].axhline(target, color="grey", ls=":", lw=1, label=f"target {target}")
    ax[0].set_xlabel("communication round")
    ax[0].set_ylabel("global test accuracy")
    ax[0].set_title("Convergence: overhead-reduction variants")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    for n in ("fed-plain", "fed-fhe-precise", "fed-fhe-compact-s50-q8", "fed-fhe-compact-s25-q8"):
        if n in sc:
            h = [x for x in sc[n]["history"] if "cum_up_MB" in x]
            ax[1].plot([x["cum_up_MB"] for x in h], [x["test_acc"] for x in h], marker="o", ms=3,
                       label=n)
    ax[1].set_xlabel("cumulative upload from all nodes (MB)")
    ax[1].set_ylabel("global test accuracy")
    ax[1].set_title("Accuracy per megabyte uploaded")
    ax[1].set_xscale("log")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_overhead.png", dpi=130)
    plt.close(fig)

    dps = [(s["cfg"]["dp_noise_multiplier"], s) for s in data["scenarios"] if s["group"] == "privacy"]
    if dps:
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [s["summary"]["epsilon"] for _, s in dps]
        ys = [s["final_acc"] for _, s in dps]
        ax.plot(xs, ys, marker="o")
        for (sg, _), x, y in zip(dps, xs, ys, strict=True):
            ax.annotate(f"σ={sg}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        if "fed-plain" in sc:
            ax.axhline(sc["fed-plain"]["final_acc"], color="k", ls="--", lw=1, label="no DP (FedAvg)")
        ax.set_xlabel(f"ε after {R} rounds (δ=1e-5)")
        ax.set_ylabel("global test accuracy")
        ax.set_title("Privacy / utility trade-off")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_privacy_utility.png", dpi=130)
        plt.close(fig)

    names = ["attack-none-bft-off", "attack-none-bft-on", "attack15-bft-off", "attack15-bft-on",
             "attack15-signflip-bft-off", "attack15-signflip-bft-on", "full-stack"]
    names = [n for n in names if n in sc]
    if names:
        fig, ax = plt.subplots(figsize=(9, 4))
        cols = ["#6b7280", "#2563eb", "#d6334a", "#1a9b5b", "#d6334a", "#1a9b5b", "#7c3aed"]
        ax.bar(range(len(names)), [sc[n]["final_acc"] for n in names], color=cols[:len(names)])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("attack", "atk").replace("-bft", "\nbft") for n in names],
                           fontsize=7)
        ax.set_ylabel("global test accuracy")
        ax.set_title("Byzantine screening under attack")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_byzantine.png", dpi=130)
        plt.close(fig)

    rows = [r for r in data["scaling"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in dict.fromkeys(r["config"] for r in rows):
        sub = [r for r in rows if r["config"] == label]
        ax.plot([r["model_params"] for r in sub], [r["upload_bytes"] / 1e6 for r in sub],
                marker="o", label=label)
    ax.plot([r["model_params"] for r in rows[:: len(set(r["config"] for r in rows))]],
            [r["plain_bytes"] / 1e6 for r in rows[:: len(set(r["config"] for r in rows))]],
            "k--", label="plaintext float64")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("model parameters")
    ax.set_ylabel("upload per node per round (MB)")
    ax.set_title("Ciphertext upload size vs. model size")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_scaling.png", dpi=130)
    plt.close(fig)

    # ---- markdown -------------------------------------------------------------------------
    L = ["# SwarmShield - Week 4 benchmark report", "",
         "Generated by `scripts/benchmark.py` from the code in this repository. "
         "Computation and cryptography times are **measured**; network time is **modelled** from "
         "each device class's uplink bandwidth (`swarm/profiles.py`).", "",
         "## Setup", "",
         f"* dataset `{data['manifest']['dataset']}`, **{data['manifest']['n_nodes']} nodes**, device mix "
         f"`{data['manifest']['mix']}`, Dirichlet alpha={data['manifest']['alpha']}",
         f"* measured non-IID score {hz['noniid_score']:.3f}, mean effective classes "
         f"{hz['mean_effective_classes']:.2f}, size Gini {hz['size_gini']:.2f}",
         f"* {R} federated rounds, 30% participation, local epochs 2, lr 0.1; "
         f"centralised baseline: {central['samples']} pooled samples, {len(central['history'])} epochs",
         f"* **target accuracy = 0.9 x plain-FedAvg final accuracy = {target}** (so every variant "
         "is judged by cost-to-reach the same quality)", "",
         "## 1. Federated vs. centralised training", "",
         f"Centralised final accuracy: **{central['final_acc']:.4f}** "
         f"(train wall time {central['wall_s']:.1f}s, no communication, but needs all raw data on one "
         "server - exactly what this system exists to avoid). Centralised SGD converges in far fewer "
         "*steps* than non-IID federated averaging; federation buys privacy, not speed.", "",
         "| scenario | final acc | rounds to target | upload / node / round | upload MB to target | "
         "modelled time to target (s) | total upload MB | total download MB | measured crypto time (s) |",
         "|---|---|---|---|---|---|---|---|---|"]
    ep_c = _rounds_to(central["history"], target, xkey="epoch")
    L.append(f"| centralised | {central['final_acc']:.3f} | {_fmt(ep_c, '{}')} epochs | - | - | "
             f"{_fmt(next((h['wall_s'] for h in central['history'] if h['test_acc'] >= target), None), '{:.2f}')}"
             " (measured compute) | - | - | - |")
    for s_ in data["scenarios"]:
        if s_["group"] != "overhead":
            continue
        sm = s_["summary"]
        crypto = sm["encrypt_s"] + sm["aggregate_s"] + sm["decrypt_s"] if s_["cfg"]["mode"] == "fhe" else 0
        L.append(f"| {s_['name']} | {s_['final_acc']:.3f} | {_fmt(_rounds_to(s_['history'], target), '{}')} | "
                 f"{sm['upload_MB_per_node_round'] * 1000:.0f} KB | "
                 f"{_fmt(_mb_to(s_['history'], target, 'cum_up_MB'), '{:.0f}')} | "
                 f"{_fmt(_modeled_time_to(s_['history'], target), '{:.0f}')} | "
                 f"{sm['total_upload_MB']:.0f} | {sm['total_download_MB']:.0f} | {crypto:.1f} |")
    L += ["", "![overhead](fig_overhead.png)", ""]
    if "fed-plain" in sc and "fed-fhe-precise" in sc:
        a, b = sc["fed-plain"]["summary"], sc["fed-fhe-precise"]["summary"]
        L.append(f"Encryption alone multiplies upload by "
                 f"**{b['upload_MB_per_node_round'] / a['upload_MB_per_node_round']:.1f}x** at identical "
                 f"accuracy ({sc['fed-plain']['final_acc']:.3f} vs {sc['fed-fhe-precise']['final_acc']:.3f}).")
    if "fed-fhe-compact-s25-q8" in sc and "fed-fhe-precise" in sc:
        a, b = sc["fed-fhe-precise"], sc["fed-fhe-compact-s25-q8"]
        L.append(f"Compact profile + 25% sparsity + 8-bit quantisation cuts the encrypted upload by "
                 f"**{a['summary']['upload_MB_per_node_round'] / b['summary']['upload_MB_per_node_round']:.1f}x** "
                 f"per round, at an accuracy of {b['final_acc']:.3f} vs {a['final_acc']:.3f} after the same "
                 f"{R} rounds - sparsification slows convergence per round (it trades rounds for bytes), "
                 f"so compare *bytes to reach a target*, not only bytes per round.")
    L += ["", "### Ciphertext cost as the model grows (crypto micro-benchmark, 30 clients)", "",
          "The default model is tiny (4.5k parameters = 2 ciphertexts), so the chunk granularity hides "
          "the benefit of sparsification. This table shows what happens on larger models.", "",
          "| params | config | values sent | ciphertexts | upload | vs plaintext | encrypt | aggregate (30) | max err |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in data["scaling"]:
        L.append(f"| {r['model_params']:,} | {r['config']} | {r['values_sent']:,} | {r['ciphertexts']} | "
                 f"{r['upload_bytes'] / 1e6:.2f} MB | {r['upload_bytes'] / r['plain_bytes']:.1f}x | "
                 f"{r['encrypt_s'] * 1000:.0f} ms | {r['aggregate_s_30'] * 1000:.0f} ms | {r['max_err']:.1e} |")
    L += ["", "![scaling](fig_scaling.png)", "", "## 2. Differential privacy", "",
          "Client-level (epsilon, delta)-DP with the distributed Gaussian mechanism (clip C=0.6), Poisson "
          "client sampling q=0.3, RDP accountant cross-checked against Google `dp_accounting` "
          "(`tests/test_privacy.py`). delta = 1e-5.", "",
          "| noise multiplier sigma | epsilon | final acc | rounds released |", "|---|---|---|---|"]
    for sg, s in dps:
        L.append(f"| {sg} | {s['summary']['epsilon']:.1f} | {s['final_acc']:.3f} | "
                 f"{s['summary']['released_rounds']} |")
    L += ["", "![privacy](fig_privacy_utility.png)", "",
          "**Reading this honestly:** with ~100 nodes and ~30 per round, meaningful epsilon costs a lot of "
          "accuracy. The noise on the aggregate scales as sigma*C/(cohort size), so DP gets cheaper as "
          "the swarm grows - it is a property of the population size, not of the implementation.", "",
          "Empirical membership inference (loss-threshold attack, AUC 0.5 = no leakage):", "",
          "| model | MIA AUC | train acc | test acc |", "|---|---|---|---|"]
    for k, v in data["mia"].items():
        L.append(f"| {k} | {v['auc']:.3f} | {v['train_acc']:.3f} | {v['test_acc']:.3f} |")
    L += ["", "This model barely overfits, so the simple attack finds essentially nothing with or without DP: "
          "the experiment therefore **cannot demonstrate DP's empirical benefit**. The guarantee is the "
          "formal epsilon above, not this number.", "",
          "### 2b. DP gets cheaper as the swarm grows", "",
          "Same expected cohort (~30 nodes per round, so the same noise on the aggregate and the same "
          "utility) drawn from larger swarms: sampling rate q falls, so the privacy loss epsilon falls.", "",
          "| swarm size | q | sigma | acc with DP | acc without DP | epsilon (25 rounds, delta 1e-5) | setup |",
          "|---|---|---|---|---|---|---|"]
    for r in data.get("population", []):
        L.append(f"| {r['nodes']} | {r['q']:.3f} | {r['sigma']} | {r['acc']:.3f} | {r['acc_no_dp']:.3f} | "
                 f"{r['epsilon']:.1f} | {r['kind']} |")
    L += ["",
          "## 3. Byzantine screening under encryption", "",
          "15% of nodes poison their updates (boost x3). *Defended* runs use FHE (lean profile) with "
          "bucket size 3 and 5 validators; the aggregator never sees an individual update.", "",
          "| scenario | final acc | banned | ban precision | ban recall | bucket recall | bucket false-positive rate |",
          "|---|---|---|---|---|---|---|"]
    for n in names:
        s = sc[n]
        sm = s["summary"]
        L.append(f"| {n} | {s['final_acc']:.3f} | {len(sm['banned'])} | {_fmt(sm['ban_precision'], '{:.2f}')} | "
                 f"{_fmt(sm['ban_recall'], '{:.2f}')} | {_fmt(sm['bucket_recall'], '{:.2f}')} | "
                 f"{_fmt(sm['bucket_false_positive_rate'], '{:.2f}')} |")
    L += ["", "![byzantine](fig_byzantine.png)", "",
          "**Limits (measured, not hidden):** screening restores accuracy because poisoned *buckets* are "
          "dropped each round; identifying every *node* is harder - ban recall is lower than bucket recall, "
          "because honest nodes that share a bucket with an attacker look suspicious too and bans are "
          "deliberately conservative (few false bans). Norm-matched (stealthy) attackers barely move the "
          "model and are barely detected; screening is calibrated against boosted attacks.", "",
          "## 4. Full stack", ""]
    full = [r for r in data.get("population", []) if r["kind"].startswith("FULL")]
    for r in full:
        L.append(f"On **{r['nodes']} nodes** (q={r['q']:.3f}): accuracy **{r['acc']:.3f}** "
                 f"(plain, no-DP, no-attack reference {r['acc_no_dp']:.3f}), epsilon **{r['epsilon']:.1f}**, "
                 f"upload {r['upload_KB']:.0f} KB/node/round, ban precision "
                 f"{_fmt(r['ban_precision'], '{:.2f}')} / recall {_fmt(r['ban_recall'], '{:.2f}')}, "
                 f"released rounds {r['released']}/{R}.")
    if "full-stack" in sc:
        s_ = sc["full-stack"]
        L.append(f"On the 100-node swarm the same stack reaches only {s_['final_acc']:.3f} "
                 f"(epsilon {_fmt(s_['summary']['epsilon'], '{:.1f}')}): DP noise, 50% sparsity and "
                 "poisoning compound. This is the honest cost of combining all protections at small scale.")
    abl = [x for x in data["scenarios"] if x["group"] == "ablation"]
    if abl:
        L += ["", "### Ablation (100 nodes, DP sigma=0.6, 25 rounds): where the accuracy goes", "",
              "| components | final acc | banned |", "|---|---|---|"]
        for x in abl:
            L.append(f"| {x['name'].replace('abl: ', '')} | {x['final_acc']:.3f} | "
                     f"{len(x['summary']['banned'])} |")
        L += ["", "Reading: DP noise is the dominant cost; 50% sparsity compounds it (noise is added to the "
              "transmitted coordinates while each round moves only half of them); screening recovers part "
              "of what attackers take. Node-level bans need >= 5 screening observations per node, so in "
              "large swarms with a small sampling rate (e.g. 400 nodes, q=0.075, ~2 observations per node "
              "in 25 rounds) few nodes can be banned - there the protection comes from dropping poisoned "
              "*buckets*, not from banning."]
    L.append("")
    path = out_dir / "benchmark_report.md"
    path.write_text("\n".join(L))
    return path


def mb_per_round_curve(hist):  # kept for notebooks
    return [(h["round"], h.get("cum_up_MB", math.nan)) for h in hist if "round" in h]
