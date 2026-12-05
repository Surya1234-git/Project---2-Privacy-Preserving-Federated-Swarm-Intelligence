"""Round orchestration for the aggregator (semi-synchronous federated rounds).

Phases:  waiting -> collecting(r) -> [screening(r)] -> aggregating -> collecting(r+1) ... -> eval -> finished

Two update protocols share this state machine:
  weights  (Week 2)  nodes upload full encrypted weights, the aggregator returns the global model
  delta    (Week 3)  nodes upload sparse / quantised / clipped / noised *updates*; the aggregator
                     appends the aggregated update to a public log that nodes replay to stay in sync

Privacy boundary: in ``fhe`` mode this class only ever holds ciphertext bytes and a public
CKKS context. The only plaintext it handles is non-sensitive metadata (n_samples, metrics,
validator scores). With ``bft`` the validators decrypt *bucket sums* (>= bucket_size updates).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from swarm import security
from swarm.config import ExperimentConfig
from swarm.crypto import ckks
from swarm.fl.aggregation import EncryptedAggregator, PayloadOps, PlainAggregator
from swarm.fl.robust import (
    SuspicionTracker,
    anomaly_scores,
    flag_buckets,
    make_buckets,
)
from swarm.fl.selection import select_for_round
from swarm.privacy.dp import PrivacyAccountant

log = logging.getLogger("swarm.coordinator")


class Reject(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class NodeInfo:
    node_id: str
    token: str
    device_class: str
    n_train: int
    n_val: int
    selected: int = 0
    submitted: int = 0
    validated: int = 0
    last_seen: float = 0.0


@dataclass
class Update:
    n_samples: int
    payload: list[bytes] | np.ndarray
    train_loss: float
    nbytes: int
    t_received: float


@dataclass
class ScreenState:
    buckets: list[list[str]]
    sums: list
    validators: list[str]
    deadline: float
    reports: dict[str, dict] = field(default_factory=dict)


@dataclass
class Coordinator:
    cfg: ExperimentConfig
    pub_ctx: object | None
    out_dir: Path
    enroll_secret: str
    admin_token: str = ""
    nodes: dict[str, NodeInfo] = field(default_factory=dict)
    phase: str = "waiting"
    round: int = 0
    attempt: int = 0
    selected: list[str] = field(default_factory=list)
    updates: dict[str, Update] = field(default_factory=dict)
    global_payload: list[bytes] | np.ndarray | None = None   # weights mode
    log_entries: dict[int, list[bytes] | np.ndarray | None] = field(default_factory=dict)  # delta
    global_version: int = 0
    deadline: float = 0.0
    quorum_at: float | None = None
    round_started: float = 0.0
    last_registration: float = 0.0
    evals: dict[int, dict[str, dict]] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    bytes_in_total: int = 0
    bytes_out_total: int = 0
    finished_at: float | None = None
    population: list[str] = field(default_factory=list)
    banned: set[str] = field(default_factory=set)
    screen: ScreenState | None = None
    screening_log: list[dict] = field(default_factory=list)

    def __post_init__(self):
        cfg = self.cfg
        self.slots = cfg.poly_modulus_degree // 2
        self.n_params = cfg.n_params
        self.delta = cfg.update_mode == "delta"
        self.n_values = cfg.k_values if self.delta else self.n_params
        if cfg.mode == "fhe":
            if self.pub_ctx is None:
                raise ValueError("fhe mode needs the public CKKS context")
            self.aggregator = EncryptedAggregator(self.pub_ctx)  # raises if secret key present
            self.ops = PayloadOps("fhe", self.pub_ctx)
        else:
            self.aggregator = PlainAggregator()
            self.ops = PayloadOps("plain")
        self.admin_token = self.admin_token or secrets.token_urlsafe(18)
        self.accountant = (PrivacyAccountant(min(1.0, cfg.participation), cfg.dp_noise_multiplier,
                                             cfg.dp_delta) if cfg.dp_noise_on else None)
        self.tracker = (SuspicionTracker(cfg.suspicion_window, cfg.suspicion_min_obs,
                                         cfg.suspicion_threshold, cfg.suspicion_ban_z,
                                         cfg.flag_zscore) if cfg.bft else None)
        self.rng_bft = np.random.default_rng(cfg.bft_seed)
        self.m_hat = 1.0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(public=True), indent=2))
        (self.out_dir / "history.jsonl").write_text("")

    # ------------------------------------------------------------------ registration / auth
    def register(self, node_id: str, device_class: str, n_train: int, n_val: int,
                 secret: str) -> NodeInfo:
        if not security.constant_time_equals(secret, self.enroll_secret):
            raise Reject(401, "bad enrollment secret")
        if not node_id or len(node_id) > 64:
            raise Reject(422, "invalid node_id")
        info = NodeInfo(node_id, security.new_token(), device_class, int(n_train), int(n_val))
        self.nodes[node_id] = info
        self.last_registration = time.monotonic()
        return info

    def authenticate(self, node_id: str | None, token: str | None) -> NodeInfo:
        info = self.nodes.get(node_id or "")
        if info is None or not security.constant_time_equals(token or "", info.token):
            raise Reject(401, "unknown node or bad token")
        info.last_seen = time.monotonic()
        return info

    def check_admin(self, token: str | None) -> None:
        if not security.constant_time_equals(token or "", self.admin_token):
            raise Reject(401, "bad admin token")

    # ------------------------------------------------------------------------ helpers
    def _eligible(self) -> list[str]:
        pool = self.population or sorted(self.nodes)
        return [n for n in pool if n in self.nodes and n not in self.banned]

    def _floor(self, n_selected: int) -> int:
        floor = self.cfg.quorum_count(n_selected)
        return max(floor, self.cfg.dp_min_participants) if self.cfg.dp_enabled else floor

    def quorum_needed(self) -> int:
        return self._floor(len(self.selected))

    # ------------------------------------------------------------------------ state machine
    def _start_round(self, r: int, attempt: int) -> None:
        cfg = self.cfg
        if r == 1 and attempt == 0:
            self.population = sorted(self.nodes)
            self.m_hat = max(1.0, cfg.participation * len(self.population))
        if self.accountant and cfg.dp_epsilon_budget > 0 and \
                self.accountant.epsilon_if_one_more() > cfg.dp_epsilon_budget:
            log.warning("privacy budget (eps=%.2f) would be exceeded by round %d - stopping early",
                        cfg.dp_epsilon_budget, r)
            self._start_eval()
            return
        while True:
            sel = select_for_round(cfg, self._eligible(), r, attempt)
            if sel and len(sel) >= self._floor(len(sel)):
                break
            attempt += 1
            if attempt >= cfg.max_attempts:
                raise RuntimeError(f"round {r}: could not draw a cohort of the required size")
        self.round, self.attempt, self.selected = r, attempt, sel
        for n in sel:
            self.nodes[n].selected += 1
        self.updates, self.quorum_at, self.screen = {}, None, None
        self.round_started = time.monotonic()
        self.deadline = self.round_started + cfg.round_timeout_s
        self.phase = "collecting"
        log.info("round %d attempt %d: selected %d/%d nodes", r, attempt, len(sel), len(self.nodes))

    def _start_eval(self) -> None:
        self.round, self.attempt = self.cfg.rounds + 1, 0
        self.selected = sorted(n for n in self.nodes if n not in self.banned)
        self.updates, self.screen = {}, None
        self.round_started = time.monotonic()
        self.deadline = self.round_started + self.cfg.round_timeout_s
        self.phase = "eval"
        log.info("final evaluation of global model v%d by %d nodes", self.global_version,
                 len(self.selected))

    async def tick(self) -> None:
        now = time.monotonic()
        if self.phase == "waiting":
            n = len(self.nodes)
            ready = (self.cfg.expected_nodes and n >= self.cfg.expected_nodes) or (
                n >= self.cfg.min_nodes and now - self.last_registration >= self.cfg.start_grace_s)
            if ready:
                self._start_round(1, 0)
        elif self.phase == "collecting":
            got, need = len(self.updates), self.quorum_needed()
            if got >= need and self.quorum_at is None:
                self.quorum_at = now
            close = (got == len(self.selected)
                     or (self.quorum_at is not None
                         and now >= self.quorum_at + self.cfg.straggler_grace_s)
                     or (now >= self.deadline and got >= need))
            if close:
                await self._aggregate()
            elif now >= self.deadline:
                log.warning("round %d attempt %d: quorum missed (%d/%d) - resampling", self.round,
                            self.attempt, got, need)
                if self.attempt + 1 >= self.cfg.max_attempts:
                    raise RuntimeError(f"round {self.round}: quorum never reached")
                self._start_round(self.round, self.attempt + 1)
        elif self.phase == "screening":
            sc = self.screen
            need = max(1, len(sc.validators) // 2 + 1)
            if len(sc.reports) == len(sc.validators) or (now >= sc.deadline and
                                                         len(sc.reports) >= need):
                await self._finish_screening()
            elif now >= sc.deadline:
                log.warning("round %d: too few validator reports (%d/%d) - round skipped",
                            self.round, len(sc.reports), len(sc.validators))
                self._finish_delta_round(None, {"skip_reason": "validators unavailable"})
        elif self.phase == "eval":
            got = len(self.evals.get(self.global_version, {}))
            if got >= len(self.selected) or (now >= self.deadline and got > 0):
                self._finish()

    # ------------------------------------------------------------------ aggregation (weights)
    async def _aggregate(self) -> None:
        if self.delta:
            await self._aggregate_delta()
            return
        self.phase = "aggregating"
        r = self.round
        ids = sorted(self.updates)
        ups = [self.updates[i] for i in ids]
        n_samples = [u.n_samples for u in ups]
        t0 = time.perf_counter()
        new_global = await asyncio.to_thread(self.aggregator.aggregate,
                                             [u.payload for u in ups], n_samples)
        agg_s = time.perf_counter() - t0
        self.global_payload, self.global_version = new_global, r
        self._record_round(ids, agg_s, n_samples=n_samples, released=True, extra={})
        self._advance(r)

    # ------------------------------------------------------------------ aggregation (delta)
    async def _aggregate_delta(self) -> None:
        cfg, r = self.cfg, self.round
        ids = sorted(self.updates)
        t0 = time.perf_counter()
        if cfg.bft:
            self.phase = "aggregating"
            buckets = make_buckets(ids, cfg.bucket_size,
                                   np.random.default_rng([cfg.bft_seed, r, self.attempt]))
            sums = await asyncio.to_thread(
                lambda: [self.ops.add_all([self.updates[n].payload for n in b]) for b in buckets])
            pool = self._eligible()
            vn = min(cfg.validators, len(pool))
            validators = sorted(self.rng_bft.choice(pool, size=vn, replace=False).tolist())
            for v in validators:
                self.nodes[v].validated += 1
            self.screen = ScreenState(buckets, sums, validators,
                                      time.monotonic() + cfg.screen_timeout_s)
            self._agg_s = time.perf_counter() - t0
            self.phase = "screening"
            log.info("round %d: %d buckets sent to %d validators", r, len(buckets), vn)
            return
        self.phase = "aggregating"
        payloads = [self.updates[n].payload for n in ids]
        m = len(ids)
        if cfg.dp_enabled:
            payload = await asyncio.to_thread(self.ops.sum_scaled, payloads, 1.0 / self.m_hat)
        elif cfg.weighting == "uniform":
            payload = await asyncio.to_thread(self.ops.sum_scaled, payloads, 1.0 / m)
        else:
            tot = float(sum(self.updates[n].n_samples for n in ids))
            ws = [self.updates[n].n_samples / tot for n in ids]
            ws[-1] = 1.0 - sum(ws[:-1])
            payload = await asyncio.to_thread(self.ops.weighted, payloads, ws)
        self._agg_s = time.perf_counter() - t0
        self._finish_delta_round(payload, {"contributors": m})

    async def _finish_screening(self) -> None:
        cfg, sc, r = self.cfg, self.screen, self.round
        self.phase = "aggregating"
        reps = list(sc.reports.values())
        base = np.array([x["base_loss"] for x in reps])
        cand = np.array([x["losses"] for x in reps])
        base_c = np.maximum(base, 1e-6)
        rel = np.median((cand - base_c[:, None]) / base_c[:, None], axis=0)
        lognorm = np.median(np.array([x["lognorm"] for x in reps]), axis=0)
        cosv = np.median(np.array([x["cos"] for x in reps]), axis=0)
        scores = anomaly_scores(rel, lognorm, cosv)
        flags = flag_buckets(scores, rel, cfg.flag_zscore, cfg.flag_margin)
        newly = self.tracker.record(r, sc.buckets, scores, flags)
        self.banned.update(newly)
        for n in newly:
            log.warning("round %d: node %s BANNED (evidence %.2f)", r, n, self.tracker.score(n))
        good = [(s, b) for s, b, f in zip(sc.sums, sc.buckets, flags, strict=True) if not f]
        m_good = sum(len(b) for _, b in good)
        info = {"buckets": len(sc.buckets), "flagged_buckets": int(sum(flags)),
                "validators": len(sc.validators), "banned_new": newly, "contributors": m_good}
        self.screening_log.append({
            "round": r, "buckets": [{"members": b, "rel_loss": float(rel[i]),
                                     "score": float(scores[i]), "flagged": bool(flags[i])}
                                    for i, b in enumerate(sc.buckets)]})
        m_min = cfg.dp_min_participants if cfg.dp_enabled else 1
        if good and m_good >= m_min:
            factor = (1.0 / self.m_hat) if cfg.dp_enabled else (1.0 / m_good)
            t0 = time.perf_counter()
            payload = await asyncio.to_thread(self.ops.sum_scaled, [s for s, _ in good], factor)
            self._agg_s = getattr(self, "_agg_s", 0.0) + time.perf_counter() - t0
            self._finish_delta_round(payload, info)
        else:
            info["skip_reason"] = f"only {m_good} clean contributors (< {m_min})"
            self._finish_delta_round(None, info)

    def _finish_delta_round(self, payload, info: dict) -> None:
        r = self.round
        released = payload is not None
        self.log_entries[r] = payload
        self.global_version = r
        if released and self.accountant:
            self.accountant.step()
        ids = sorted(self.updates)
        self._record_round(ids, getattr(self, "_agg_s", 0.0), n_samples=[
            self.updates[i].n_samples for i in ids], released=released, extra=info)
        self._agg_s = 0.0
        self._advance(r)

    # ------------------------------------------------------------------ bookkeeping
    def _record_round(self, ids: list[str], agg_s: float, *, n_samples: list[int], released: bool,
                      extra: dict) -> None:
        r = self.round
        ups = [self.updates[i] for i in ids]
        tot = float(sum(n_samples)) or 1.0
        prev = self.evals.get(r - 1, {})
        ev_n = sum(e["n"] for e in prev.values())
        dropped = [n for n in self.selected if n not in self.updates]
        by_class: dict[str, int] = {}
        for n in dropped:
            c = self.nodes[n].device_class
            by_class[c] = by_class.get(c, 0) + 1
        entry = {
            "round": r, "attempt": self.attempt, "selected": len(self.selected),
            "received": len(ids), "dropped": len(dropped), "dropped_by_class": by_class,
            "released": released, "n_samples": int(tot),
            "train_loss": float(sum(u.train_loss * u.n_samples for u in ups) / tot),
            "bytes_in": sum(u.nbytes for u in ups), "aggregate_s": agg_s,
            "wall_s": time.monotonic() - self.round_started,
            "eval_of_version": r - 1,
            "eval_acc": (sum(e["acc"] * e["n"] for e in prev.values()) / ev_n) if ev_n else None,
            "eval_loss": (sum(e["loss"] * e["n"] for e in prev.values()) / ev_n) if ev_n else None,
            "eval_nodes": len(prev), **extra,
        }
        if self.accountant:
            entry["epsilon"] = self.accountant.epsilon()
        self._log_history(entry)

    def _advance(self, r: int) -> None:
        self.updates = {}
        self.screen = None
        if r < self.cfg.rounds:
            self._start_round(r + 1, 0)
        else:
            self._start_eval()

    def _finish(self) -> None:
        v = self.global_version
        ev = self.evals.get(v, {})
        n = sum(e["n"] for e in ev.values())
        entry = {
            "round": self.cfg.rounds + 1, "eval_of_version": v, "eval_nodes": len(ev),
            "eval_acc": (sum(e["acc"] * e["n"] for e in ev.values()) / n) if n else None,
            "eval_loss": (sum(e["loss"] * e["n"] for e in ev.values()) / n) if n else None,
        }
        if self.accountant:
            entry["epsilon"] = self.accountant.epsilon()
        self._log_history(entry)
        self.phase = "finished"
        self.finished_at = time.monotonic()
        summary = {
            "mode": self.cfg.mode, "rounds": self.cfg.rounds, "nodes": len(self.nodes),
            "final_global_acc": entry["eval_acc"], "final_global_loss": entry["eval_loss"],
            "bytes_in_total": self.bytes_in_total, "bytes_out_total": self.bytes_out_total,
            "model_params": self.n_params, "values_per_update": self.n_values,
            "epsilon": entry.get("epsilon"), "banned": sorted(self.banned),
            "released_rounds": sum(1 for h in self.history if h.get("released")),
            "skipped_rounds": sum(1 for h in self.history if h.get("released") is False),
        }
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        (self.out_dir / "admin_overview.json").write_text(json.dumps(self.admin_overview()))
        log.info("finished: final federated accuracy %s", entry["eval_acc"])

    def _log_history(self, entry: dict) -> None:
        self.history.append(entry)
        with open(self.out_dir / "history.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        acc = entry.get("eval_acc")
        log.info("round %s done: %s", entry["round"],
                 f"global v{entry['eval_of_version']} acc={acc:.4f}" if acc is not None
                 else "no eval yet")

    # ------------------------------------------------------------------------- node-facing
    def status(self, node_id: str) -> dict:
        banned = node_id in self.banned
        validator = bool(self.phase == "screening" and self.screen
                         and node_id in self.screen.validators
                         and node_id not in self.screen.reports)
        return {
            "phase": self.phase, "round": self.round, "attempt": self.attempt,
            "selected": (node_id in self.selected and self.phase in ("collecting", "eval")
                         and not banned),
            "already_submitted": node_id in self.updates,
            "validator": validator, "banned": banned,
            "total_rounds": self.cfg.rounds, "model_version": self.global_version,
            "seconds_left": max(0.0, self.deadline - time.monotonic()),
        }

    def current_global(self) -> tuple[int, list[bytes] | None]:
        if self.global_payload is None:
            return 0, None
        if self.cfg.mode == "plain":
            return self.global_version, [np.asarray(self.global_payload, np.float64).tobytes()]
        return self.global_version, list(self.global_payload)

    def log_since(self, since: int) -> tuple[dict, list[bytes]]:
        """Update-log entries (since, global_version] as (header, chunks)."""
        entries, chunks = [], []
        for v in range(since + 1, self.global_version + 1):
            p = self.log_entries.get(v)
            if p is None:
                entries.append({"version": v, "empty": True, "chunks": 0})
                continue
            parts = ([np.asarray(p, np.float64).tobytes()] if self.cfg.mode == "plain" else list(p))
            entries.append({"version": v, "empty": False, "chunks": len(parts)})
            chunks.extend(parts)
        return {"entries": entries, "n_values": self.n_values}, chunks

    def screen_bundle(self) -> tuple[dict, list[bytes]]:
        sc = self.screen
        chunks: list[bytes] = []
        for s in sc.sums:
            chunks.extend([np.asarray(s, np.float64).tobytes()] if self.cfg.mode == "plain"
                          else list(s))
        return {"round": self.round, "attempt": self.attempt,
                "sizes": [len(b) for b in sc.buckets]}, chunks

    def _decode_payload(self, chunks: list[bytes]) -> list[bytes] | np.ndarray:
        if self.cfg.mode == "plain":
            if len(chunks) != 1 or len(chunks[0]) != self.n_values * 8:
                raise Reject(422, f"plain update must be one float64 vector of {self.n_values} values")
            arr = np.frombuffer(chunks[0], dtype=np.float64).copy()
            if not np.all(np.isfinite(arr)):
                raise Reject(422, "non-finite weights")
            return arr
        try:
            ckks.validate_ciphertext_chunks(self.pub_ctx, chunks, self.n_values, self.slots)
        except ckks.CryptoError as exc:
            raise Reject(422, str(exc)) from exc
        return chunks

    def _check_open(self, node_id: str, round_id: int, attempt: int, phase: str) -> None:
        if node_id in self.banned:
            raise Reject(403, "node is banned")
        if self.phase != phase or round_id != self.round or attempt != self.attempt:
            raise Reject(409, f"not accepting {phase} for round {round_id}/{attempt} "
                              f"(server: {self.phase} {self.round}/{self.attempt})")
        if node_id not in self.selected:
            raise Reject(403, "node was not selected for this round")

    async def submit_update(self, node: NodeInfo, round_id: int, attempt: int, signature: str,
                            body: bytes, meta: dict, chunks: list[bytes]) -> None:
        self._check_open(node.node_id, round_id, attempt, "collecting")
        if node.node_id in self.updates:
            raise Reject(409, "duplicate update")
        if not security.verify_update(node.token, node.node_id, round_id, attempt, body,
                                      signature):
            raise Reject(401, "bad update signature")
        n_samples = int(meta.get("n_samples", 0))
        if not (0 < n_samples <= 10_000_000):
            raise Reject(422, "invalid n_samples")
        payload = await asyncio.to_thread(self._decode_payload, chunks)
        self._check_open(node.node_id, round_id, attempt, "collecting")  # state may have changed
        if node.node_id in self.updates:
            raise Reject(409, "duplicate update")
        self.updates[node.node_id] = Update(n_samples, payload, float(meta.get("train_loss", 0.0)),
                                            len(body), time.monotonic())
        node.submitted += 1
        self.bytes_in_total += len(body)
        ev = meta.get("eval_prev_global")
        if ev and round_id - 1 >= 0:
            self._store_eval(round_id - 1, node.node_id, ev)

    def submit_eval(self, node: NodeInfo, round_id: int, attempt: int, ev: dict) -> None:
        self._check_open(node.node_id, round_id, attempt, "eval")
        self._store_eval(self.global_version, node.node_id, ev)

    def submit_screen(self, node: NodeInfo, data: dict) -> None:
        sc = self.screen
        if self.phase != "screening" or sc is None or node.node_id not in sc.validators:
            raise Reject(403, "not a validator for the current screening")
        if int(data.get("round", -1)) != self.round or int(data.get("attempt", -1)) != self.attempt:
            raise Reject(409, "stale screening report")
        if node.node_id in sc.reports:
            raise Reject(409, "duplicate report")
        b = len(sc.buckets)
        try:
            rep = {"base_loss": float(data["base_loss"]),
                   "losses": [float(x) for x in data["losses"]],
                   "lognorm": [float(x) for x in data["lognorm"]],
                   "cos": [float(x) for x in data["cos"]]}
        except (KeyError, TypeError, ValueError) as exc:
            raise Reject(422, "bad screening report") from exc
        vals = [rep["base_loss"], *rep["losses"], *rep["lognorm"], *rep["cos"]]
        if any(len(rep[k]) != b for k in ("losses", "lognorm", "cos")) or \
                not all(math.isfinite(v) for v in vals):
            raise Reject(422, "screening report has wrong shape or non-finite values")
        sc.reports[node.node_id] = rep

    def _store_eval(self, version: int, node_id: str, ev: dict) -> None:
        try:
            rec = {"loss": float(ev["loss"]), "acc": float(ev["acc"]), "n": int(ev["n"])}
        except (KeyError, TypeError, ValueError) as exc:
            raise Reject(422, "bad eval payload") from exc
        if not (0.0 <= rec["acc"] <= 1.0) or rec["n"] <= 0 or not math.isfinite(rec["loss"]):
            raise Reject(422, "eval values out of range")
        self.evals.setdefault(version, {})[node_id] = rec

    # ------------------------------------------------------------------------- reporting
    def snapshot(self) -> dict:
        by_class: dict[str, int] = {}
        for n in self.nodes.values():
            by_class[n.device_class] = by_class.get(n.device_class, 0) + 1
        return {"phase": self.phase, "round": self.round, "mode": self.cfg.mode,
                "registered": len(self.nodes), "by_class": by_class,
                "model_version": self.global_version, "history": self.history,
                "bytes_in_total": self.bytes_in_total, "bytes_out_total": self.bytes_out_total}

    def admin_overview(self) -> dict:
        cfg = self.cfg
        snap = self.tracker.snapshot() if self.tracker else {}
        nodes, classes = [], {}
        for n in sorted(self.nodes.values(), key=lambda x: x.node_id):
            s = snap.get(n.node_id, {})
            rate = (n.submitted / n.selected) if n.selected else None
            nodes.append({
                "id": n.node_id, "class": n.device_class, "n_train": n.n_train,
                "selected": n.selected, "submitted": n.submitted, "validated": n.validated,
                "participation_rate": rate, "suspicion": s.get("score", 0.0),
                "obs": s.get("obs", 0), "banned": n.node_id in self.banned,
                "banned_round": s.get("banned_round"),
                "in_round": n.node_id in self.selected and self.phase == "collecting",
                "submitted_now": n.node_id in self.updates,
            })
            c = classes.setdefault(n.device_class, {"nodes": 0, "selected": 0, "submitted": 0})
            c["nodes"] += 1
            c["selected"] += n.selected
            c["submitted"] += n.submitted
        for c in classes.values():
            c["participation_rate"] = (c["submitted"] / c["selected"]) if c["selected"] else None
        return {
            "phase": self.phase, "round": self.round, "total_rounds": cfg.rounds,
            "mode": cfg.mode, "registered": len(self.nodes), "history": self.history,
            "nodes": nodes, "classes": classes, "banned": sorted(self.banned),
            "epsilon": self.accountant.epsilon() if self.accountant else None,
            "epsilon_budget": cfg.dp_epsilon_budget or None, "delta": cfg.dp_delta,
            "bytes_in_total": self.bytes_in_total, "bytes_out_total": self.bytes_out_total,
            "screening": self.screening_log[-5:],
            "config": {k: v for k, v in cfg.to_dict(public=True).items() if k in (
                "mode", "update_mode", "ckks_profile", "sparsity", "quant_bits", "dp_clip",
                "dp_noise_multiplier", "bft", "bucket_size", "validators", "participation",
                "rounds")},
        }
