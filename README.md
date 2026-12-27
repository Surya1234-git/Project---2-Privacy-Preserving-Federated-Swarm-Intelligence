# Project 2: Privacy-Preserving Federated Swarm Intelligence (SwarmShield)

SwarmShield (originally FedSwarm) is a privacy-preserving federated learning framework that trains neural networks across simulated heterogeneous edge devices (mobile phones, IoT sensors, and gateways) without ever transmitting raw data to a central server. Each device keeps its data locally, trains on a highly non-IID data shard, protects its update with sparsification, stochastic quantization, and calibrated differential privacy noise, and encrypts it with Fully Homomorphic Encryption (CKKS via TenSEAL) before upload. The blind aggregator performs homomorphic aggregation directly on ciphertexts while Byzantine-fault-tolerant bucketed screening detects and bans poisoning attackers, monitored via an authenticated administrative dashboard.

## Project Status

- **Week 1 (Done):** Docker Compose edge-device network, capacity-aware non-IID Dirichlet data partitioning, baseline FedAvg
- **Week 2 (Done):** TenSEAL CKKS Fully Homomorphic Encryption, blind encrypted ciphertext aggregation, HMAC upload signing, CI/CD & commit policy
- **Week 3 (Done):** Gradient sparsification & stochastic quantization with error feedback, distributed Differential Privacy with RDP accountant, Byzantine-fault-tolerant bucketed screening & red-team attacks
- **Week 4 (Done):** Comprehensive benchmark suite (centralized vs. federated, scaling, DP, Byzantine), offline admin dashboard (`/dashboard`), security/operations documentation

## Repository Structure

- `swarmshield-week1-4/` — Complete Weeks 1–4 SwarmShield implementation, tests, benchmark reports, admin dashboard, and documentation
- `.github/workflows/ci.yml` — Repository-root CI pipeline (ruff lint, pytest unit/integration, crypto validation, Docker smoke test, benchmark smoke test)
- `swarmshield-week1-2/` — Weeks 1–2 mid-review snapshot
- `fedswarm-week1/` — Initial Week 1 prototype

## Quick Start (`swarmshield-week1-4/`)

```bash
cd swarmshield-week1-4
python -m swarm.data.prepare --nodes 100 --alpha 0.2 --out data/shards
python -m swarm.sim.run --shards data/shards --mode both --rounds 15
python scripts/validate_encrypted_aggregation.py
python -m pytest -m "not integration" -v
```

On Windows PowerShell, you can also run `powershell -File swarmshield-week1-4/scripts/tasks.ps1 test` (or `lint`, `validate`, `sim`, `bench`).

## Final Deliverable Report

See `swarmshield-week1-4/reports/FHE_Federated_Learning_Security_and_Benchmark_Report.md` for the consolidated cryptographic validation, differential privacy, Byzantine screening, and benchmark findings.

Developed as part of the Data Science & Machine Learning internship at Zaalima Development Pvt. Ltd. (built and maintained solo on the `chaitanya` branch).
