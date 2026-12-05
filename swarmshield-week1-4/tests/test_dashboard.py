import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _jsdom_available() -> bool:
    if not shutil.which("node"):
        return False
    r = subprocess.run(["node", "-e", "require('jsdom')"], cwd=ROOT, capture_output=True)
    return r.returncode == 0


@pytest.mark.skipif(not _jsdom_available(), reason="needs node + `npm i --no-save jsdom`")
def test_dashboard_renders_and_is_xss_safe(tmp_path):
    fixture = {
        "phase": "collecting", "round": 3, "total_rounds": 10, "mode": "fhe", "registered": 2,
        "history": [{"round": 1, "selected": 2, "received": 2, "dropped": 0, "eval_of_version": 0,
                     "eval_acc": 0.2, "epsilon": 0.5},
                    {"round": 2, "selected": 2, "received": 1, "dropped": 1, "eval_of_version": 1,
                     "eval_acc": 0.4, "epsilon": 0.9, "flagged_buckets": 1, "contributors": 1}],
        "nodes": [{"id": "node-0001", "class": "phone", "n_train": 5, "selected": 2, "submitted": 2,
                   "validated": 0, "participation_rate": 1.0, "suspicion": 0.1, "obs": 2,
                   "banned": False, "banned_round": None, "in_round": True, "submitted_now": True}],
        "classes": {"phone": {"nodes": 1, "selected": 2, "submitted": 2, "participation_rate": 1.0}},
        "banned": ["x"], "epsilon": 0.9, "epsilon_budget": 5.0, "delta": 1e-5,
        "bytes_in_total": 1e6, "bytes_out_total": 2e6,
        "screening": [{"round": 2, "buckets": [{"members": ["node-0001"], "rel_loss": 0.4,
                                                "score": 5.0, "flagged": True}]}],
        "config": {"mode": "fhe", "update_mode": "delta", "ckks_profile": "compact", "sparsity": 0.5,
                   "quant_bits": 8, "dp_clip": 0.6, "dp_noise_multiplier": 1.0, "bft": True,
                   "bucket_size": 3},
    }
    f = tmp_path / "overview.json"
    f.write_text(json.dumps(fixture))
    r = subprocess.run(["node", "tests/js/dashboard_smoke.js", str(f)], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
