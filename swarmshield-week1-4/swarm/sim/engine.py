"""In-process swarm simulator (no network, no Docker).

Runs the *same* learning, selection, dropout, compression, DP, screening and aggregation code
as the networked system, so results here carry over to the Docker swarm. Because everything
lives in one process this class may decrypt to score the model on a global test set - a
privilege the real aggregator never has. Decryption of bucket sums by validators and of the
aggregate by nodes is performed exactly where it happens in the real protocol.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from swarm.config import ExperimentConfig
from swarm.crypto import ckks
from swarm.fl.aggregation import EncryptedAggregator, PayloadOps, PlainAggregator
from swarm.fl.robust import (
    SuspicionTracker,
    anomaly_scores,
    flag_buckets,
    geometry_stats,
    make_buckets,
    relative_loss_change,
)
from swarm.fl.selection import dropout_draw, select_for_round
from swarm.models.mlp import MLP
from swarm.node.attacks import AttackSpec, choose_malicious
from swarm.node.trainer import LocalTrainer, Shard
from swarm.privacy import compression
from swarm.privacy.dp import PrivacyAccountant
from swarm.profiles import DEVICE_PROFILES


@dataclass
class SimResult:
    mode: str
    history: list[dict]
    final_acc: float
    final_loss: float
    global_weights: list[np.ndarray] = field(default_factory=list)  # per version, if kept
    summary: dict = field(default_factory=dict)
    final_model: np.ndarray | None = None
    malicious: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "final_acc": self.final_acc, "final_loss": self.final_loss,
                "summary": self.summary, "malicious": self.malicious, "history": self.history}


def load_swarm(shards_dir: str | Path) -> tuple[dict, dict[str, Shard], tuple[np.ndarray, np.ndarray]]:
    d = Path(shards_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    shards = {n["node_id"]: Shard.load(d / f"{n['node_id']}.npz") for n in manifest["nodes"]}
    t = np.load(d / "global_test.npz")
    return manifest, shards, (t["x"].astype(np.float64), t["y"].astype(np.int64))


def run_simulation(shards_dir: str | Path, cfg: ExperimentConfig, *, mode: str | None = None,
                   dropouts: bool = True, keep_weights: bool = False, verbose: bool = False,
                   malicious_fraction: float = 0.0, attack: AttackSpec | None = None,
                   liar_validators: bool = False, loaded: tuple | None = None) -> SimResult:
    if mode and mode != cfg.mode:
        cfg = ExperimentConfig.from_dict({**cfg.to_dict(), "mode": mode})
    mode = cfg.mode
    manifest, shards, (xt, yt) = loaded or load_swarm(shards_dir)
    cfg.input_dim, cfg.num_classes = manifest["input_dim"], manifest["num_classes"]
    classes = {n["node_id"]: n["device_class"] for n in manifest["nodes"]}
    node_ids = sorted(shards)
    attack = attack or AttackSpec("label_flip" if malicious_fraction > 0 else "none")
    malicious = choose_malicious(node_ids, malicious_fraction, cfg.selection_seed)
    trainers = {nid: LocalTrainer(nid, sh, cfg, attack if nid in malicious else None)
                for nid, sh in shards.items()}

    scorer = MLP(cfg.dims, seed=cfg.model_seed)
    n_params = scorer.n_params
    delta_mode = cfg.update_mode == "delta"
    k = cfg.k_values if delta_mode else n_params
    global_w = scorer.get_flat()
    versions = [global_w.copy()] if keep_weights else []

    secret_ctx = codec = None
    if mode == "fhe":
        secret_ctx = ckks.new_secret_context(cfg.poly_modulus_degree, cfg.coeff_mod_bit_sizes,
                                             cfg.scale_bits)
        pub = ckks.load_context(ckks.export_public(secret_ctx), require_secret=False)
        codec = ckks.CKKSCodec(secret_ctx, k, cfg.poly_modulus_degree)
        enc_agg = EncryptedAggregator(pub)
        ops = PayloadOps("fhe", pub)
    else:
        enc_agg = None
        ops = PayloadOps("plain")
    plain_agg = PlainAggregator()

    def dec(payload) -> np.ndarray:
        return codec.decrypt(payload) if mode == "fhe" else np.asarray(payload)

    def score(w):
        scorer.set_flat(w)
        return scorer.evaluate(xt, yt)

    population = len(node_ids)
    m_hat = max(1.0, cfg.participation * population)
    m_min = cfg.dp_min_participants if cfg.dp_enabled else 1
    accountant = PrivacyAccountant(min(1.0, cfg.participation), cfg.dp_noise_multiplier,
                                   cfg.dp_delta) if cfg.dp_noise_on else None
    tracker = SuspicionTracker(cfg.suspicion_window, cfg.suspicion_min_obs,
                               cfg.suspicion_threshold, cfg.suspicion_ban_z,
                               cfg.flag_zscore) if cfg.bft else None
    banned: set[str] = set()
    node_version = {n: 0 for n in node_ids}
    log_sizes: dict[int, int] = {}        # bytes of each aggregated entry (broadcast cost)
    totals = {"up": 0, "down": 0, "released": 0, "skipped": 0, "bucket_tp": 0, "bucket_fp": 0,
              "bucket_fn": 0, "bucket_tn": 0, "encrypt_s": 0.0, "aggregate_s": 0.0,
              "decrypt_s": 0.0, "train_s": 0.0}
    first_ban_round = None

    loss0, acc0 = score(global_w)
    history = [{"round": 0, "test_acc": acc0, "test_loss": loss0}]
    rng_val = np.random.default_rng(cfg.bft_seed)

    for r in range(1, cfg.rounds + 1):
        t_round = time.perf_counter()
        if accountant and cfg.dp_epsilon_budget > 0 and \
                accountant.epsilon_if_one_more() > cfg.dp_epsilon_budget:
            history.append({"round": r, "stopped": "privacy budget exhausted",
                            "epsilon": accountant.epsilon(), "test_acc": history[-1]["test_acc"],
                            "test_loss": history[-1]["test_loss"]})
            break
        eligible = [n for n in node_ids if n not in banned]
        idx = compression.make_mask(n_params, k, cfg.mask_seed, r) if delta_mode else None
        attempt, got, selected = 0, [], []
        while True:
            selected = select_for_round(cfg, eligible, r, attempt)
            got = [n for n in selected if not (dropouts and dropout_draw(
                trainers[n].crc, r, attempt, DEVICE_PROFILES[classes[n]].dropout_p))]
            need = max(cfg.quorum_count(len(selected)), m_min if cfg.dp_enabled else 1)
            if selected and len(got) >= need:
                break
            attempt += 1
            if attempt >= cfg.max_attempts:
                raise RuntimeError(f"round {r}: quorum never reached")
        dropped = [n for n in selected if n not in got]

        # --- node-side: bring the local model up to date, then train & upload ---------------
        payloads, n_samples, train_losses, sent_norms = {}, {}, [], []
        t0 = time.perf_counter()
        node_train_s: dict[str, float] = {}
        for nid in got:
            tn = time.perf_counter()
            tr = trainers[nid]
            if delta_mode:
                tr.set_global(global_w)
                vals, st = tr.train_update(r, attempt, idx)
                train_losses.append(st["train_loss"])
                sent_norms.append(st["sent_norm"])
                payload_plain = vals
            else:
                tr.set_global(global_w)
                w, loss = tr.train(r)
                train_losses.append(loss)
                payload_plain = w
            payloads[nid] = payload_plain
            n_samples[nid] = tr.n_train
            node_train_s[nid] = time.perf_counter() - tn
        totals["train_s"] += time.perf_counter() - t0

        info: dict = {}
        t0 = time.perf_counter()
        wire_payloads = ({n: codec.encrypt(v) for n, v in payloads.items()} if mode == "fhe"
                         else payloads)
        info["encrypt_s_per_node"] = (time.perf_counter() - t0) / max(len(got), 1) \
            if mode == "fhe" else 0.0
        totals["encrypt_s"] += info["encrypt_s_per_node"] * len(got)
        up_bytes = PayloadOps.nbytes(next(iter(wire_payloads.values())))
        info["upload_bytes_per_node"] = up_bytes
        totals["up"] += up_bytes * len(got)

        released, flagged_info = True, {}
        agg_payload = None
        t0 = time.perf_counter()
        if not delta_mode:
            if mode == "fhe":
                agg_payload = enc_agg.aggregate([wire_payloads[n] for n in got],
                                                [n_samples[n] for n in got])
                new_w = codec.decrypt(agg_payload)
            else:
                new_w = plain_agg.aggregate([wire_payloads[n] for n in got],
                                            [n_samples[n] for n in got])
                agg_payload = new_w
            global_w = new_w
            log_sizes[r] = PayloadOps.nbytes(agg_payload)
        else:
            members = list(got)
            if cfg.bft:
                rng_b = np.random.default_rng([cfg.bft_seed, r, attempt])
                buckets = make_buckets(members, cfg.bucket_size, rng_b)
                sums = [ops.add_all([wire_payloads[n] for n in b]) for b in buckets]
                # validators: random eligible nodes, each decrypts only the bucket SUMS
                v_n = min(cfg.validators, len(eligible))
                vals = sorted(rng_val.choice(eligible, size=v_n, replace=False).tolist())
                base_l, cand_l = [], []
                cand_vals = [dec(s) / len(b) for s, b in zip(sums, buckets, strict=True)]
                for v in vals:
                    tv = trainers[v]
                    tv.set_global(global_w)
                    b0 = tv.evaluate_global()["loss"]
                    if liar_validators and v in malicious:
                        base_l.append(b0)
                        cand_l.append(list(b0 * (1 + rng_val.normal(0, 1, len(buckets)))))
                        continue
                    base_l.append(b0)
                    cand_l.append([tv.candidate_loss(cv, idx) for cv in cand_vals])
                rel = relative_loss_change(np.array(base_l), np.array(cand_l))
                lognorm, cosv = geometry_stats(cand_vals)
                ascore = anomaly_scores(rel, lognorm, cosv)
                flags = flag_buckets(ascore, rel, cfg.flag_zscore, cfg.flag_margin)
                newly = tracker.record(r, buckets, ascore, flags)
                for b, f in zip(buckets, flags, strict=True):
                    contaminated = any(n in malicious for n in b)
                    totals["bucket_tp"] += int(f and contaminated)
                    totals["bucket_fp"] += int(f and not contaminated)
                    totals["bucket_fn"] += int((not f) and contaminated)
                    totals["bucket_tn"] += int((not f) and not contaminated)
                banned.update(newly)
                if newly and first_ban_round is None:
                    first_ban_round = r
                good = [(s, b) for s, b, f in zip(sums, buckets, flags, strict=True) if not f]
                m_good = sum(len(b) for _, b in good)
                flagged_info = {"buckets": len(buckets), "flagged_buckets": int(sum(flags)),
                                "validators": len(vals), "banned_new": newly,
                                "bucket_rel_change": [float(x) for x in rel],
                                "bucket_lognorm": [float(x) for x in lognorm],
                                "bucket_cos": [float(x) for x in cosv],
                                "bucket_contaminated": [any(n in malicious for n in b)
                                                        for b in buckets]}
                if m_good >= max(m_min, 1) and good:
                    factor = (1.0 / m_hat) if cfg.dp_enabled else (1.0 / m_good)
                    agg_payload = ops.sum_scaled([s for s, _ in good], factor)
                    flagged_info["contributors"] = m_good
                else:
                    released = False
            else:
                m_c = len(members)
                if cfg.dp_enabled:
                    agg_payload = ops.sum_scaled([wire_payloads[n] for n in members], 1.0 / m_hat)
                elif cfg.weighting == "uniform":
                    agg_payload = ops.sum_scaled([wire_payloads[n] for n in members], 1.0 / m_c)
                else:
                    tot = float(sum(n_samples[n] for n in members))
                    ws = [n_samples[n] / tot for n in members]
                    ws[-1] = 1.0 - sum(ws[:-1])
                    agg_payload = ops.weighted([wire_payloads[n] for n in members], ws)
            if released and agg_payload is not None:
                t1 = time.perf_counter()
                agg_vals = dec(agg_payload)
                totals["decrypt_s"] += time.perf_counter() - t1
                global_w = global_w.copy()
                global_w[idx] += agg_vals
                log_sizes[r] = PayloadOps.nbytes(agg_payload)
                for n in got:
                    trainers[n].commit()
            else:
                log_sizes[r] = 0
        info["aggregate_s"] = time.perf_counter() - t0
        totals["aggregate_s"] += info["aggregate_s"]
        if delta_mode:
            totals["released" if released else "skipped"] += 1
            if released and accountant:
                accountant.step()

        # --- downloads: each participant fetches the log entries it is missing -------------
        down_node: dict[str, int] = {}
        for n in got:
            if delta_mode:
                missing = range(node_version[n] + 1, r)   # entries up to r-1 (before training)
                down_node[n] = sum(log_sizes.get(v, 0) for v in missing)
                node_version[n] = r - 1
            else:
                down_node[n] = log_sizes.get(r - 1, 0)
            totals["down"] += down_node[n]
        if flagged_info:                                  # validators fetch every bucket sum
            screen_bytes = sum(PayloadOps.nbytes(x) for x in sums) * flagged_info["validators"]
            totals["down"] += screen_bytes
        # modelled round latency: slowest participant (compute x device slowdown + transfer at the
        # device's uplink/downlink) + aggregation + screening round-trip. Real measured crypto times.
        lat = []
        for n in got:
            p = DEVICE_PROFILES[classes[n]]
            comp = (node_train_s[n] + info.get("encrypt_s_per_node", 0.0)) * p.compute_x
            net = (up_bytes + down_node[n]) * 8.0 / (p.bw_kbps * 1000.0)
            lat.append(comp + net)
        modeled = (max(lat) if lat else 0.0) + info["aggregate_s"]
        if flagged_info:
            slow_bw = min(p.bw_kbps for p in DEVICE_PROFILES.values())
            modeled += (sum(PayloadOps.nbytes(x) for x in sums) * 8.0 / (slow_bw * 1000.0))
        totals["modeled_s"] = totals.get("modeled_s", 0.0) + modeled
        if keep_weights:
            versions.append(global_w.copy())
        loss, acc = score(global_w)
        by_class: dict[str, int] = {}
        for n in dropped:
            by_class[classes[n]] = by_class.get(classes[n], 0) + 1
        tot_s = float(sum(n_samples.values()))
        entry = {
            "round": r, "attempt": attempt, "selected": len(selected), "received": len(got),
            "dropped": len(dropped), "dropped_by_class": by_class, "released": released,
            "train_loss": float(np.dot(train_losses, list(n_samples.values())) / tot_s),
            "test_acc": acc, "test_loss": loss, "wall_s": time.perf_counter() - t_round,
            "mean_sent_norm": float(np.mean(sent_norms)) if sent_norms else None,
            "modeled_round_s": modeled, "cum_up_MB": totals["up"] / 1e6,
            "cum_down_MB": totals["down"] / 1e6,
            "malicious_in_round": sum(n in malicious for n in got), **info, **flagged_info,
        }
        if accountant:
            entry["epsilon"] = accountant.epsilon()
        history.append(entry)
        if verbose:
            extra = f"  eps {entry['epsilon']:.2f}" if accountant else ""
            extra += f"  flagged {flagged_info['flagged_buckets']}/{flagged_info['buckets']}" \
                if flagged_info else ""
            print(f"[{mode:5}] round {r:3d}  recv {len(got):3d}/{len(selected):3d}  "
                  f"test_acc {acc:.4f}{extra}")

    banned_list = sorted(banned)
    tp = len(set(banned_list) & set(malicious))
    summary = {
        "upload_MB_per_node_round": (totals["up"] / max(sum(h.get("received", 0) for h in history), 1))
        / 1e6,
        "total_upload_MB": totals["up"] / 1e6, "total_download_MB": totals["down"] / 1e6,
        "released_rounds": totals["released"], "skipped_rounds": totals["skipped"],
        "epsilon": accountant.epsilon() if accountant else None,
        "ban_precision": (tp / len(banned_list)) if banned_list else None,
        "ban_recall": (tp / len(malicious)) if malicious else None,
        "banned": banned_list, "first_ban_round": first_ban_round,
        "bucket_recall": (totals["bucket_tp"] / max(totals["bucket_tp"] + totals["bucket_fn"], 1))
        if malicious else None,
        "bucket_false_positive_rate": totals["bucket_fp"] / max(totals["bucket_fp"] + totals["bucket_tn"], 1)
        if cfg.bft else None,
        "modeled_total_s": totals.get("modeled_s", 0.0),
        "encrypt_s": totals["encrypt_s"], "aggregate_s": totals["aggregate_s"],
        "decrypt_s": totals["decrypt_s"], "train_s": totals["train_s"],
        "ciphertext_chunks": codec.n_chunks if codec else None,
    }
    return SimResult(mode, history, history[-1]["test_acc"], history[-1]["test_loss"], versions,
                     summary, global_w, malicious)
