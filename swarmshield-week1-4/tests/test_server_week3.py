"""Week-3 protocol tests: update log, validator screening, bans, admin API (in-process server)."""

import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from swarm import security, wire
from swarm.config import ExperimentConfig
from swarm.server.app import create_app

SECRET, ADMIN = "s3", "admin-tok"


def _enroll(c, nid):
    r = c.post("/register", json={"node_id": nid, "device_class": "phone", "n_train": 10,
                                  "n_val": 5, "enroll_secret": SECRET})
    return {"Authorization": f"Bearer {r.json()['token']}", "X-Node-Id": nid}, r.json()["token"]


def _wait(c, h, pred, t=15):
    end = time.time() + t
    s = {}
    while time.time() < end:
        s = c.get("/status", headers=h).json()
        if pred(s):
            return s
        time.sleep(0.1)
    raise AssertionError(f"timeout, last status {s}")


def _upload(c, h, tok, nid, rnd, att, values, n=10):
    body = wire.pack([json.dumps({"n_samples": n, "train_loss": 1.0}).encode(),
                      np.asarray(values, np.float64).tobytes()])
    sig = security.sign_update(tok, nid, rnd, att, body)
    return c.post("/update", content=body, headers={**h, "X-Round": str(rnd), "X-Attempt": str(att),
                                                    "X-Signature": sig})


@pytest.fixture()
def bft_env(tmp_path):
    cfg = ExperimentConfig(mode="plain", rounds=2, participation=1.0, min_selected=8, quorum=1.0,
                           input_dim=4, num_classes=3, hidden=(5,), expected_nodes=8, bft=True,
                           bucket_size=2, validators=3, round_timeout_s=30, screen_timeout_s=30,
                           straggler_grace_s=0.3, bft_seed=1)
    app = create_app(cfg, public_ctx_path=None, out_dir=str(tmp_path), enroll_secret=SECRET,
                     admin_token=ADMIN)
    with TestClient(app) as c:
        yield c, app.state.coordinator


def test_screening_flow_drops_poisoned_bucket_and_logs_update(bft_env):
    c, coord = bft_env
    nodes = {f"n{i}": _enroll(c, f"n{i}") for i in range(8)}
    h0 = nodes["n0"][0]
    _wait(c, h0, lambda s: s["phase"] == "collecting")
    k = coord.n_values
    rng = np.random.default_rng(0)
    attacker = "n3"
    for n, (h, t) in nodes.items():
        v = rng.normal(0, 0.01, k) if n != attacker else rng.normal(0, 5.0, k)
        assert _upload(c, h, t, n, 1, 0, v).status_code == 200
    _wait(c, h0, lambda s: s["phase"] == "screening")
    sc = coord.screen
    assert len(sc.buckets) == 4 and sorted(x for b in sc.buckets for x in b) == sorted(nodes)
    validators = list(sc.validators)
    outsider = next(n for n in nodes if n not in validators)

    # access control: only drafted validators may fetch buckets / report
    assert c.get("/screen", headers=nodes[outsider][0]).status_code == 403
    rep = {"round": 1, "attempt": 0, "base_loss": 1.0, "losses": [0.9] * 4, "lognorm": [0.0] * 4,
           "cos": [0.5] * 4}
    assert c.post("/screen/report", headers=nodes[outsider][0], json=rep).status_code == 403
    v0 = validators[0]
    r = c.get("/screen", headers=nodes[v0][0])
    assert r.status_code == 200
    parts = wire.unpack(r.content)
    assert json.loads(parts[0])["sizes"] == [len(b) for b in sc.buckets] and len(parts) == 5
    bad = dict(rep, losses=[0.9, 0.9])                                    # wrong shape
    assert c.post("/screen/report", headers=nodes[v0][0], json=bad).status_code == 422
    junk = dict(rep, losses=[0.9, 0.9, 0.9, "x"])                         # non-numeric
    assert c.post("/screen/report", headers=nodes[v0][0], json=junk).status_code == 422
    assert c.post("/screen/report", headers=nodes[v0][0], json=dict(rep, round=9)).status_code == 409

    # honest validators: the bucket holding the attacker doubles the loss, the others improve
    poisoned = next(i for i, b in enumerate(sc.buckets) if attacker in b)
    losses = [0.9] * 4
    losses[poisoned] = 3.5
    good = dict(rep, losses=losses, lognorm=[0.0 if i != poisoned else 2.0 for i in range(4)],
                cos=[0.5 if i != poisoned else -0.2 for i in range(4)])
    for v in validators:
        assert c.post("/screen/report", headers=nodes[v][0], json=good).status_code == 200
    assert c.post("/screen/report", headers=nodes[v0][0], json=good).status_code == 409  # duplicate

    s = _wait(c, h0, lambda s: s["model_version"] == 1)
    entry = coord.history[0]
    assert entry["flagged_buckets"] == 1 and entry["released"] and entry["contributors"] == 6
    assert attacker not in [m for b in coord.screening_log[0]["buckets"] if not b["flagged"]
                            for m in b["members"]]
    # the aggregated update is published on the log and equals the mean of the clean buckets
    r = c.get("/log", params={"since": 0}, headers=h0)
    parts = wire.unpack(r.content)
    header = json.loads(parts[0])
    assert header["entries"] == [{"version": 1, "empty": False, "chunks": 1}]
    agg = np.frombuffer(parts[1], np.float64)
    assert agg.shape == (k,) and np.max(np.abs(agg)) < 0.05          # poison did not leak in
    assert s["phase"] in ("collecting", "eval")


def test_banned_nodes_are_excluded_and_rejected(bft_env):
    c, coord = bft_env
    nodes = {f"n{i}": _enroll(c, f"n{i}") for i in range(8)}
    h0 = nodes["n0"][0]
    _wait(c, h0, lambda s: s["phase"] == "collecting")
    coord.banned.add("n5")
    h5, t5 = nodes["n5"]
    st = c.get("/status", headers=h5).json()
    assert st["banned"] and not st["selected"]
    assert _upload(c, h5, t5, "n5", 1, 0, np.zeros(coord.n_values)).status_code == 403
    assert "n5" not in coord._eligible()


def test_admin_api_and_dashboard_access_control(bft_env):
    c, coord = bft_env
    for i in range(3):
        _enroll(c, f"n{i}")
    assert c.get("/admin/overview").status_code == 401
    assert c.get("/admin/overview", headers={"X-Admin-Token": "nope"}).status_code == 401
    r = c.get("/admin/overview", headers={"X-Admin-Token": ADMIN})
    assert r.status_code == 200
    d = r.json()
    assert d["registered"] == 3 and d["config"]["bft"] is True and len(d["nodes"]) == 3
    assert "bft_seed" not in json.dumps(d)
    page = c.get("/dashboard")
    assert page.status_code == 200 and "SwarmShield" in page.text and "<script>" in page.text
    # nodes must never learn the secret screening seed
    reg = c.post("/register", json={"node_id": "x", "n_train": 1, "n_val": 1,
                                    "enroll_secret": SECRET}).json()
    assert "bft_seed" not in reg["config"]


def test_dp_release_gate_and_budget_on_the_server(tmp_path):
    cfg = ExperimentConfig(mode="plain", rounds=5, participation=1.0, quorum=1.0, input_dim=4,
                           num_classes=3, hidden=(5,), expected_nodes=4, dp_clip=1.0,
                           dp_noise_multiplier=1.0, dp_min_participants=4, dp_epsilon_budget=0.01,
                           straggler_grace_s=0.2)
    app = create_app(cfg, public_ctx_path=None, out_dir=str(tmp_path), enroll_secret=SECRET)
    with TestClient(app) as c:
        nodes = {f"n{i}": _enroll(c, f"n{i}") for i in range(4)}
        h0 = nodes["n0"][0]
        # eps after 1 round (q=1, sigma=1) far exceeds 0.01 -> training stops before round 1
        s = _wait(c, h0, lambda s: s["phase"] in ("eval", "finished"))
        assert s["round"] == cfg.rounds + 1 and s["model_version"] == 0


def test_admin_overview_empty_mixed_classes_and_screening_window(tmp_path):
    cfg = ExperimentConfig(mode="plain", rounds=3, participation=1.0, quorum=1.0, input_dim=4,
                           num_classes=3, hidden=(5,), expected_nodes=4, bft=True, bucket_size=2,
                           validators=2, round_timeout_s=30, screen_timeout_s=30)
    app = create_app(cfg, public_ctx_path=None, out_dir=str(tmp_path), enroll_secret=SECRET,
                     admin_token=ADMIN)
    with TestClient(app) as c:
        coord = app.state.coordinator
        assert c.get("/admin/overview", headers={"X-Admin-Token": ""}).status_code == 401
        empty = c.get("/admin/overview", headers={"X-Admin-Token": ADMIN}).json()
        assert empty["registered"] == 0 and empty["nodes"] == [] and empty["classes"] == {}
        assert empty["epsilon"] is None and empty["screening"] == []

        c.post("/register", json={"node_id": "n-iot", "device_class": "iot", "n_train": 10,
                                  "n_val": 5, "enroll_secret": SECRET})
        c.post("/register", json={"node_id": "n-phone", "device_class": "phone", "n_train": 10,
                                  "n_val": 5, "enroll_secret": SECRET})
        coord.banned.update({"n-phone", "n-iot"})
        coord.screening_log = [{"round": i, "buckets": []} for i in range(1, 8)]

        ov = c.get("/admin/overview", headers={"X-Admin-Token": ADMIN}).json()
        assert ov["registered"] == 2
        assert ov["banned"] == ["n-iot", "n-phone"]
        assert ov["classes"]["iot"]["participation_rate"] is None
        assert ov["classes"]["phone"]["nodes"] == 1
        assert [s["round"] for s in ov["screening"]] == [3, 4, 5, 6, 7]
