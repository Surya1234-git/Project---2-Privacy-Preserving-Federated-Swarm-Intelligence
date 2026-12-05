#!/usr/bin/env python3
"""Run the Week-4 benchmark and write reports/benchmark/ (json, markdown, figures).

    python scripts/benchmark.py                       # 100 nodes, 25 rounds (several minutes)
    python scripts/benchmark.py --quick               # 40 nodes, 10 rounds (CI-speed smoke)
    python scripts/benchmark.py --shards data/shards  # reuse your own shards
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm.bench.suite import run_suite, write_report  # noqa: E402
from swarm.data.prepare import prepare  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards")
    ap.add_argument("--nodes", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="reports/benchmark")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rounds, nodes = (10, 40) if a.quick else (a.rounds, a.nodes)
    tmp = None
    shards = a.shards
    if not shards:
        tmp = tempfile.TemporaryDirectory()
        shards = tmp.name
        prepare(Path(shards), nodes=nodes, alpha=a.alpha, n_samples=12_000 if a.quick else 30_000,
                min_size=30, seed=42)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = run_suite(Path(shards), out, rounds=rounds, central_epochs=10 if a.quick else 25,
                     only=a.only)
    print("report:", write_report(data, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
