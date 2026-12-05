"""Edge node: one process per simulated device (one container in the Docker swarm).

Life cycle: wait for aggregator -> enrol -> poll status -> when selected: sync the global model,
score it on local validation data, train locally, protect the update (clip / sparsify /
quantise / noise), encrypt, sign, upload. When drafted as a *validator*: decrypt the bucket sums
the aggregator built and report how each would change the local validation loss.
Raw data never leaves this process; in fhe mode neither do plaintext updates.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from swarm import security, wire
from swarm.config import ExperimentConfig
from swarm.crypto import ckks
from swarm.fl.robust import geometry_stats
from swarm.fl.selection import dropout_draw
from swarm.node.attacks import AttackSpec
from swarm.node.trainer import LocalTrainer, Shard
from swarm.privacy import compression
from swarm.profiles import DEVICE_PROFILES

log = logging.getLogger("swarm.node")


class EdgeNode:
    def __init__(self, node_id: str, shard_path: str, server_url: str, enroll_secret: str,
                 device_class: str = "phone", secret_ctx_path: str | None = None,
                 time_scale: float = 1.0, poll_s: float = 1.0, emulate: bool = True,
                 attack: AttackSpec | None = None):
        self.node_id = node_id
        self.shard = Shard.load(shard_path)
        self.profile = DEVICE_PROFILES[device_class]
        self.url = server_url.rstrip("/")
        self.enroll_secret = enroll_secret
        self.secret_ctx_path = secret_ctx_path
        self.time_scale, self.poll_s, self.emulate = time_scale, poll_s, emulate
        self.attack = attack or AttackSpec()
        self.http = httpx.Client(timeout=60.0)
        self.token = ""
        self.cfg: ExperimentConfig | None = None
        self.trainer: LocalTrainer | None = None
        self.codec: ckks.CKKSCodec | None = None
        self.done: set[tuple] = set()

    # ------------------------------------------------------------------ plumbing
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}", "X-Node-Id": self.node_id}

    def _wait_for_server(self, max_wait: float = 180.0) -> None:
        t0, delay = time.time(), 0.5
        while True:
            try:
                if self.http.get(f"{self.url}/healthz").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if time.time() - t0 > max_wait:
                raise SystemExit(f"{self.node_id}: aggregator unreachable at {self.url}")
            time.sleep(delay)
            delay = min(delay * 1.5, 3.0)

    def register(self) -> None:
        r = self.http.post(f"{self.url}/register", json={
            "node_id": self.node_id, "device_class": self.profile.name,
            "n_train": len(self.shard.y_train), "n_val": len(self.shard.y_val),
            "enroll_secret": self.enroll_secret})
        r.raise_for_status()
        data = r.json()
        self.token = data["token"]
        self.cfg = ExperimentConfig.from_dict(data["config"])
        cfg = self.cfg
        if self.shard.x_train.shape[1] != cfg.input_dim:
            raise SystemExit(f"shard has {self.shard.x_train.shape[1]} features but the experiment "
                             f"expects {cfg.input_dim} (set SWARM_INPUT_DIM / SWARM_NUM_CLASSES)")
        self.trainer = LocalTrainer(self.node_id, self.shard, cfg, self.attack)
        self.n_params = self.trainer.model.n_params
        self.n_values = cfg.k_values if cfg.update_mode == "delta" else self.n_params
        if cfg.mode == "fhe":
            if not self.secret_ctx_path:
                raise SystemExit("fhe mode needs the secret context (SWARM_SECRET_CTX)")
            ctx = ckks.load_context(Path(self.secret_ctx_path).read_bytes(), require_secret=True)
            self.codec = ckks.CKKSCodec(ctx, self.n_values, cfg.poly_modulus_degree)

    def _sleep(self, seconds: float) -> None:
        if self.emulate and seconds > 0:
            time.sleep(seconds * self.time_scale)

    def _decode(self, chunks: list[bytes]) -> np.ndarray:
        if self.cfg.mode == "fhe":
            return self.codec.decrypt(chunks)
        return np.frombuffer(chunks[0], dtype=np.float64)

    # ------------------------------------------------------------------ model sync
    def _download_global(self, expect_version: int) -> bool:
        """Week-2 protocol: fetch the full global model."""
        r = self.http.get(f"{self.url}/global", headers=self._headers())
        r.raise_for_status()
        version = int(r.headers.get("x-model-version", "0"))
        if version != expect_version:
            log.warning("%s: global version %d != expected %d, skipping", self.node_id, version,
                        expect_version)
            return False
        if r.status_code == 204:
            return True  # version 0: every node already holds the same seeded initial model
        self._sleep(len(r.content) * 8 / (self.profile.bw_kbps * 1000))
        chunks = wire.unpack(r.content)
        flat = self.codec.decrypt(chunks) if self.cfg.mode == "fhe" else \
            np.frombuffer(chunks[0], dtype=np.float64)
        self.trainer.set_global(flat)
        return True

    def _sync(self, expect_version: int) -> bool:
        """Delta protocol: replay the public update log from the version we hold."""
        if self.cfg.update_mode != "delta":
            return self._download_global(expect_version)
        if self.trainer.version == expect_version:
            return True
        r = self.http.get(f"{self.url}/log", params={"since": self.trainer.version},
                          headers=self._headers())
        r.raise_for_status()
        self._sleep(len(r.content) * 8 / (self.profile.bw_kbps * 1000))
        parts = wire.unpack(r.content)
        header, chunks, pos = json.loads(parts[0]), parts[1:], 0
        cfg = self.cfg
        for e in header["entries"]:
            idx = compression.make_mask(self.n_params, cfg.k_values, cfg.mask_seed, e["version"])
            if e["empty"]:
                self.trainer.apply_aggregate(None, idx)
                continue
            vals = self._decode(chunks[pos:pos + e["chunks"]])
            pos += e["chunks"]
            self.trainer.apply_aggregate(vals, idx)
        if self.trainer.version != expect_version:
            log.warning("%s: synced to v%d, expected v%d", self.node_id, self.trainer.version,
                        expect_version)
            return False
        return True

    # ------------------------------------------------------------------ one round
    def do_train_round(self, round_id: int, attempt: int) -> None:
        cfg = self.cfg
        if not self._sync(round_id - 1):
            return
        ev = self.trainer.evaluate_global()  # score the model we just received (version r-1)
        if dropout_draw(self.trainer.crc, round_id, attempt, self.profile.dropout_p) \
                and self.emulate:
            log.info("%s (%s) went offline in round %d", self.node_id, self.profile.name, round_id)
            return
        t0 = time.perf_counter()
        stats: dict = {}
        if cfg.update_mode == "delta":
            idx = compression.make_mask(self.n_params, cfg.k_values, cfg.mask_seed, round_id)
            values, stats = self.trainer.train_update(round_id, attempt, idx)
            loss = stats["train_loss"]
        else:
            values, loss = self.trainer.train(round_id)
        took = time.perf_counter() - t0
        self._sleep(max(0.0, (self.profile.compute_x - 1.0) * took))  # straggler emulation
        if cfg.mode == "fhe":
            chunks = self.codec.encrypt(values)  # encrypted BEFORE leaving the device
        else:
            chunks = [np.asarray(values, dtype=np.float64).tobytes()]
        meta = {"n_samples": self.trainer.n_train, "train_loss": loss, "eval_prev_global": ev}
        body = wire.pack([json.dumps(meta).encode(), *chunks])
        self._sleep(len(body) * 8 / (self.profile.bw_kbps * 1000))  # uplink emulation
        sig = security.sign_update(self.token, self.node_id, round_id, attempt, body)
        r = self.http.post(f"{self.url}/update", content=body, headers={
            **self._headers(), "X-Round": str(round_id), "X-Attempt": str(attempt),
            "X-Signature": sig, "Content-Type": "application/octet-stream"})
        if r.status_code == 200:
            self.trainer.commit()
        else:
            log.warning("%s: update rejected (%d): %s", self.node_id, r.status_code, r.text)

    def do_validate(self, round_id: int, attempt: int, model_version: int) -> None:
        """Validator duty: score each decrypted bucket mean on local validation data."""
        cfg = self.cfg
        if not self._sync(model_version):
            return
        r = self.http.get(f"{self.url}/screen", headers=self._headers())
        if r.status_code != 200:
            return
        parts = wire.unpack(r.content)
        header, chunks = json.loads(parts[0]), parts[1:]
        sizes = header["sizes"]
        per = len(chunks) // len(sizes)
        idx = compression.make_mask(self.n_params, cfg.k_values, cfg.mask_seed, header["round"])
        means = []
        for b, size in enumerate(sizes):
            means.append(self._decode(chunks[b * per:(b + 1) * per]) / size)
        base = self.trainer.evaluate_global()["loss"]
        losses = [self.trainer.candidate_loss(m, idx) for m in means]
        lognorm, cosv = geometry_stats(means)
        rep = {"round": header["round"], "attempt": header["attempt"], "base_loss": base,
               "losses": losses, "lognorm": [float(x) for x in lognorm],
               "cos": [float(x) for x in cosv]}
        rr = self.http.post(f"{self.url}/screen/report", headers=self._headers(), json=rep)
        if rr.status_code != 200:
            log.warning("%s: screening report rejected (%d): %s", self.node_id, rr.status_code,
                        rr.text)

    def do_eval(self, round_id: int, attempt: int, version: int) -> None:
        if not self._sync(version):
            return
        ev = self.trainer.evaluate_global()
        r = self.http.post(f"{self.url}/eval", headers=self._headers(),
                           json={"round": round_id, "attempt": attempt, "eval": ev})
        if r.status_code != 200:
            log.warning("%s: eval rejected (%d): %s", self.node_id, r.status_code, r.text)

    # ------------------------------------------------------------------ main loop
    def run(self) -> int:
        self._wait_for_server()
        self.register()
        log.info("%s (%s) enrolled: %d train / %d val samples%s", self.node_id, self.profile.name,
                 len(self.shard.y_train), len(self.shard.y_val),
                 f" [ATTACK {self.attack.kind}]" if self.attack.active else "")
        failures, announced_ban = 0, False
        while True:
            try:
                st = self.http.get(f"{self.url}/status", headers=self._headers())
                st.raise_for_status()
                s = st.json()
                failures = 0
            except httpx.HTTPError as exc:
                failures += 1
                if failures > 40:
                    log.error("%s: lost the aggregator (%s)", self.node_id, exc)
                    return 1
                time.sleep(1.0)
                continue
            if s["phase"] == "finished":
                log.info("%s: swarm finished", self.node_id)
                return 0
            if s.get("banned") and not announced_ban:
                announced_ban = True
                log.warning("%s: banned by the aggregator", self.node_id)
            key = (s["phase"], s["round"], s["attempt"])
            try:
                if s["selected"] and not s["already_submitted"] and key not in self.done:
                    self.done.add(key)
                    if s["phase"] == "collecting":
                        self.do_train_round(s["round"], s["attempt"])
                    else:
                        self.do_eval(s["round"], s["attempt"], s["model_version"])
                elif s.get("validator") and ("v", *key) not in self.done:
                    self.done.add(("v", *key))
                    self.do_validate(s["round"], s["attempt"], s["model_version"])
            except httpx.HTTPError as exc:
                log.warning("%s: network error in %s: %s", self.node_id, key, exc)
            time.sleep(self.poll_s * (0.6 + 0.8 * random.random()))  # jitter: no thundering herd


def main() -> None:
    logging.basicConfig(level=os.environ.get("SWARM_LOG", "INFO"),
                        format="%(asctime)s %(name)s %(message)s")
    e = os.environ.get
    node = EdgeNode(
        node_id=e("SWARM_NODE_ID", "node-0001"),
        shard_path=e("SWARM_SHARD", "/data/shard.npz"),
        server_url=e("SWARM_SERVER_URL", "http://aggregator:8080"),
        enroll_secret=e("SWARM_ENROLL_SECRET", "dev-enroll-secret-change-me"),
        device_class=e("SWARM_DEVICE_CLASS", "phone"),
        secret_ctx_path=e("SWARM_SECRET_CTX"),
        time_scale=float(e("SWARM_TIME_SCALE", "1.0")),
        poll_s=float(e("SWARM_POLL_S", "1.0")),
        emulate=e("SWARM_EMULATE", "1") == "1",
        attack=AttackSpec(e("SWARM_ATTACK", "none"), float(e("SWARM_ATTACK_BOOST", "3.0"))),
    )
    sys.exit(node.run())


if __name__ == "__main__":
    main()
