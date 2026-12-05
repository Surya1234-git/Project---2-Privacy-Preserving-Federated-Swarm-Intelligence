# SwarmShield - Privacy-Preserving Federated Swarm Intelligence (Weeks 1-4)

Federated learning over a simulated **swarm of heterogeneous edge devices** (phones, IoT sensors,
gateways). Raw data never leaves a device; the aggregator averages **CKKS ciphertexts** with a public
key only; updates are clipped, noised (differential privacy), compressed, and screened for poisoning -
all while the aggregator stays blind to individual updates.

```mermaid
flowchart LR
  KA[Key authority] -- secret.ctx --> N[Edge nodes<br/>phone / iot / gateway]
  KA -- public.ctx --> AG[Aggregator<br/>public key only]
  N -- "Enc(clipped, sparse, quantised, noised update)" --> AG
  AG -- "Enc bucket sums" --> V[Validators<br/>random nodes]
  V -- "scores per bucket" --> AG
  AG -- "Enc(aggregated update) on public log" --> N
  AD[Admin browser] -- "/dashboard + token" --> AG
```

## Coverage of the project brief

| Brief item | Where |
|---|---|
| **W1** Docker Compose network of hundreds of isolated nodes | `scripts/gen_compose.py`, `Dockerfile` |
| **W1** highly non-IID data | `swarm/data/partition.py`, `swarm/data/prepare.py` |
| **W1** baseline FedAvg | `PlainAggregator`, `SWARM_MODE=plain` |
| **W2** TenSEAL FHE, weights encrypted before leaving the device | `swarm/crypto/ckks.py`, `swarm/node/client.py` |
| **W2** aggregation directly on ciphertexts | `EncryptedAggregator`, `PayloadOps` |
| **W2** commit rules + CI/CD, crypto peer review | `scripts/check_commit_msg.py`, `.github/`, `docs/GIT_WORKFLOW.md` |
| **W3** FHE overhead: gradient quantisation + sparsification | `swarm/privacy/compression.py`, `swarm/crypto/profiles.py` |
| **W3** Differential Privacy: calibrated noise on local gradients | `swarm/privacy/dp.py`, `LocalTrainer.train_update` |
| **W3** Byzantine-fault-tolerant aggregation, drop malicious nodes | `swarm/fl/robust.py`, `Coordinator` screening phase |
| **W4** profile network overhead & convergence vs centralised | `swarm/bench/suite.py` -> `reports/benchmark/` |
| **W4** admin dashboard: accuracy, participation, malicious actors | `swarm/server/static/dashboard.html`, `/admin/overview` |
| **W4** documentation of security guarantees and operations | `docs/` |

## Quick start (no Docker needed)

```bash
make setup                         # venv + deps + git hooks
make data NODES=100 ALPHA=0.2      # non-IID shards + report + heatmap
make sim                           # plain vs encrypted FedAvg in-process
python -m swarm.sim.run --mode fhe --ckks-profile compact --sparsity 0.5 --quant-bits 8 \
    --dp-clip 0.6 --dp-noise 1.0 --bft --malicious 0.15 --lr 0.1       # the whole Week-3 stack
make validate                      # mathematical validation -> reports/
make bench                         # Week-4 benchmark -> reports/benchmark/ (a few minutes)
make local-net MODE=fhe            # REAL aggregator + node processes over HTTP
make test-all                      # full test suite (incl. real-process integration tests)
```

## Container swarm + dashboard

```bash
cp .env.example .env                # set SWARM_ENROLL_SECRET (and optionally SWARM_ADMIN_TOKEN)
make data NODES=100 ALPHA=0.2
make compose-secure                 # compact CKKS + 50% sparse + 8-bit + DP + Byzantine screening
make up                             # keygen -> aggregator -> 100 nodes
# open the URL logged by the aggregator:  http://localhost:8080/dashboard#token=...
make demo-attack                    # 30 nodes, 15% label-flip attackers - watch them get caught
```

Measured node footprint ~65 MB RSS, so 100 nodes need ~7-8 GB RAM. Apple-silicon without an arm64
`tenseal` wheel: `DOCKER_DEFAULT_PLATFORM=linux/amd64`. Full runbook: `docs/OPERATIONS.md`.

## What is different from a textbook FL demo

**Week 1-2:** capacity-aware Dirichlet partitioning with a *measured* non-IID score; device-class
behaviour (dropout, stragglers, bandwidth, CPU/RAM limits); semi-synchronous rounds with quorum;
blind aggregator enforced in code (refuses a secret-key context, rejects plaintext/malformed uploads);
federated evaluation (nodes score the model, the aggregator cannot); signed uploads; hardened containers;
daily-commit audit tooling.

**Week 3:**
1. *Shared-mask random-k sparsification* - the only sparsification that survives slot-wise CKKS
   addition (top-k would leak indices) - with error feedback.
2. *Quantisation as a precision budget*: it does not shrink a ciphertext, it lets you shrink the
   scheme. Three CKKS profiles, all within the 128-bit-security bound; the compact profile's error is
   checked against the quantiser step.
3. *Distributed DP + encryption*: every node clips and adds N(0, (sigma*C/sqrt(m_min))^2); the
   aggregator only sees ciphertexts, so only the aggregate is observable. Poisson sampling, fixed
   denominator, a **release gate** (no release below m_min contributors), an RDP **accountant
   cross-checked against Google `dp_accounting`**, and optional epsilon-budget enforcement.
4. *Byzantine screening without seeing updates*: bucket the ciphertexts (free, additions only), let a few
   random validators decrypt only the bucket sums and score them on local data, drop anomalous buckets,
   and ban nodes whose evidence stays an outlier across rounds (group-testing style).
5. A red-team toolkit (`label_flip`, `sign_flip`, `scale`, `noise`) wired through the simulator, the
   real nodes and the compose generator.

**Week 4:** one benchmark that reports bytes/time *to a target accuracy* (not just per round), models
network time from device bandwidth, shows how ciphertext cost scales with model size, how DP gets
cheaper with swarm size, and an ablation of where accuracy goes; an offline dashboard (no CDN, XSS-tested).

## Measured results (from this repository, `reports/benchmark/benchmark_report.md`)

100 nodes, Dirichlet alpha=0.2 (non-IID score 0.42), 25 rounds, 30% participation:

* Encryption: **18.3x** upload (36 KB -> 663 KB) at identical accuracy (0.835 vs 0.835).
* Compact profile + 8-bit: 255 KB (2.6x smaller); + 25% sparsity: 85 KB (**7.8x** smaller) but fewer
  coordinates per round means slower convergence (0.739 vs 0.835 after 25 rounds). Bytes *to reach the
  target*: precise 207 MB, compact+q8 80 MB, compact+50%+q8 72 MB.
* DP at 100 nodes is expensive: sigma=1.0 -> epsilon 12.4, accuracy 0.554 (no DP: 0.799 in delta mode).
  With 400 nodes and the same cohort (same utility, 0.540) epsilon falls to **3.7**.
* Byzantine (15% attackers, FHE): label-flip 0.599 -> **0.760**; sign-flip 0.488 -> **0.682**; clean swarm
  unharmed (0.799 vs 0.800). Ban precision 0.80-1.00, recall 0.33-0.53 (bans are deliberately conservative).
* Centralised training reaches 0.938 and converges in far fewer steps - federation buys privacy, not speed.
* The simple membership-inference attack measures AUC ~0.50 with and without DP: this model barely
  overfits, so the experiment **cannot** show DP's empirical benefit; the formal epsilon is the guarantee.

## Honest limitations (details in `docs/`)

* One CKKS secret key is shared by all nodes (simulation shortcut; threshold/multiparty HE is the real answer).
* The aggregator still learns metadata: sample counts, evaluation metrics, participation, timing.
* DP guarantees are stated under explicit assumptions (`docs/PRIVACY_GUARANTEES.md`); malicious nodes add
  no noise, validators see bucket sums with weaker noise, floating-point caveats apply.
* FHE protects individual updates; it is **not** a zero-knowledge proof system.
* Screening is calibrated against boosted attacks; stealthy attackers are barely detected, majority
  contamination degrades it, and honest members of a dropped bucket are collateral (`docs/BYZANTINE_DESIGN.md`).
* Transport is HTTP with HMAC auth: add TLS for anything beyond a lab.
* The Docker files were generated and YAML-validated but could not be executed where this repository
  was authored; the identical code path is exercised by the `local-net` integration tests (real
  aggregator + real node processes over HTTP, including the full Week-3 stack with attackers).
  The dashboard is tested for correctness and XSS-safety in jsdom, but its visual layout could not be
  screenshot-verified in a real browser.

## Layout

```
swarm/
  data/      datasets, capacity-aware Dirichlet partitioner, shard writer
  models/    numpy MLP with flat-vector interface (+ FedProx local SGD)
  fl/        FedAvg, client selection (fixed / Poisson), bucketed screening + suspicion tracker
  crypto/    CKKS codec + homomorphic sum/scale, parameter profiles, key authority, validation suite
  privacy/   compression (mask, quantiser), DP (clip, noise, RDP accountant), membership inference
  server/    coordinator (round state machine) + FastAPI aggregator + dashboard
  node/      edge-node client, local trainer (update pipeline), adversary models
  sim/       in-process simulator, local multi-process network runner
  bench/     Week-4 benchmark suite
scripts/     compose generator, validation, benchmark, commit policy, streak audit, hooks
tests/       unit, crypto, privacy, adversarial protocol, integration, dashboard (jsdom), policy
docs/        architecture, privacy guarantees, Byzantine design, security model, operations, git workflow,
             review checklist, daily plan
reports/     encrypted-aggregation validation, benchmark report + figures
```
