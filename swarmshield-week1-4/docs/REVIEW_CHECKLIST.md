# Review evidence map

## Mid-project review (end of Week 2)

| Review item | How to demonstrate | Expected |
|---|---|---|
| Simulated edge-node network operational, holding localized data | `make data NODES=100 ALPHA=0.2 && make compose && make up`; show `data/shards/heterogeneity.png`, `manifest.json` | 100 containers enrol; each mounts one shard; non-IID score ~0.4 |
| Baseline FedAvg syncing weights | `make compose MODE=plain && make up` (or `make local-net MODE=plain`), `runs/latest/history.jsonl` | `eval_acc` rises round over round |
| Encrypted ciphertext aggregation mathematically validated | `make validate`, open `reports/encrypted_aggregation_validation.md` | all sections PASS; error ~1e-7 |
| Aggregator never decrypts | blindness section of the report; `tests/test_crypto.py::test_aggregator_cannot_hold_or_use_secret_key` | PASS |
| Crypto peer review enforced | open a PR touching `swarm/crypto/` or `swarm/privacy/`: CI fails without `crypto-reviewed` label | gate demonstrated |
| Daily commits | `python scripts/commit_streak.py --start <day1> --days 28` | no MISSING days |

## Final project review (end of Week 4)

| Review item | How to demonstrate | Expected |
|---|---|---|
| **FHE and Differential Privacy integrated into the training loop** | `make compose-secure && make up`; dashboard shows epsilon rising per released round; or `python -m swarm.sim.run --mode fhe --ckks-profile compact --dp-clip 0.6 --dp-noise 1.0 --quant-bits 8 --sparsity 0.5` | epsilon in `history.jsonl`; accountant matches Google `dp_accounting` (`pytest tests/test_privacy.py`) |
| FHE overhead addressed by quantisation + sparsification | `reports/benchmark/benchmark_report.md` sections 1 and "ciphertext cost as the model grows" | compact + 25% sparse + 8-bit: ~7.8x smaller upload per round than Week-2 precise; trade-off with convergence stated |
| **Byzantine fault tolerance identifying poisoned nodes** | `make demo-attack`; dashboard "Malicious actors" counter, swarm map (red tiles) and screening panel; or `--bft --malicious 0.15` in the simulator | poisoned buckets dropped every round, attackers banned; accuracy recovered (0.599 -> 0.760 for 15% label-flip) |
| Network overhead & convergence time vs centralised training | `make bench`; section 1 table (rounds, upload MB and modelled time *to target*) | federation costs rounds and bytes; encryption ~18x upload; centralised is faster but needs pooled raw data |
| Administrative dashboard | open `/dashboard` while a run is live; `pytest tests/test_dashboard.py` (needs node + jsdom) | accuracy, participation by class/node, epsilon, malicious actors, bucket screening |
| **Final benchmark report and privacy guarantees documented** | `reports/FHE_Federated_Learning_Security_and_Benchmark_Report.md`, `reports/benchmark/benchmark_report.md`, `docs/PRIVACY_GUARANTEES.md`, `docs/SECURITY_MODEL.md`, `docs/BYZANTINE_DESIGN.md`, `docs/OPERATIONS.md` | assumptions and non-guarantees stated |

### Talking points / questions to be ready for
* Why shared-mask random-k and not top-k? (CKKS adds slot-wise; indices would leak.)
* Why does quantisation not shrink a ciphertext, and what does it buy? (smaller CKKS parameters.)
* Why a fixed denominator in DP aggregation, and what is the release gate for?
* Why can DP be cheap at 400 nodes but expensive at 100? (sampling rate q.)
* How do you detect poisoning when you cannot see updates? (bucket sums + validators + tomography.)
* What are the false-ban and stealth-attacker limits? (`docs/BYZANTINE_DESIGN.md`.)
* What is *not* protected? (shared key, metadata, validators' bucket view, no ZK proof.)
