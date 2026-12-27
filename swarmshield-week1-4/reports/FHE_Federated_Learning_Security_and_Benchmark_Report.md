# FHE Federated Learning Security & Benchmark Report (SwarmShield)

**Project:** Project 2 — Privacy-Preserving Federated Swarm Intelligence  
**Implementation Root:** `swarmshield-week1-4/`  
**Detailed Evidence Sources:**  
- `reports/encrypted_aggregation_validation.md`  
- `reports/benchmark/benchmark_report.md`  
- `docs/SECURITY_MODEL.md`, `docs/PRIVACY_GUARANTEES.md`, `docs/BYZANTINE_DESIGN.md`

---

## 1. Executive Summary

SwarmShield trains a neural network (4,522-parameter NumPy MLP) across a simulated swarm of heterogeneous edge devices (`phone`, `iot`, `gateway`) without moving raw training shards off the devices. Individual model updates are clipped, compressed (shared-mask random-k sparsification with error feedback + stochastic quantization), noised under client-level Differential Privacy (DP), signed with HMAC, and encrypted using TenSEAL CKKS Fully Homomorphic Encryption (FHE) before upload. A blind aggregator averages ciphertexts directly using only the public CKKS context while Byzantine-fault-tolerant bucketed screening drops poisoned buckets and bans persistent attackers.

---

## 2. Cryptographic & Security Guarantees

### 2.1 Homomorphic Aggregation Validation (`reports/encrypted_aggregation_validation.md`)
- **Overall validation status:** `PASS`
- **Homomorphism check** (`Dec(sum p_k Enc(w_k)) == sum p_k w_k`): worst relative error `4.38e-07` (tolerance `1e-05`).
- **Algebraic laws** (order invariance, idempotence, linearity, dropout renormalization): max absolute error `5.94e-07` (tolerance `4e-05`).
- **Aggregator blindness & input hardening:**
  - Public context contains no secret key; `EncryptedAggregator` and server startup refuse any context containing a secret key.
  - Rejects malformed payloads (garbage bytes, wrong chunk count, truncated ciphertexts, plaintext in `fhe` mode).
- **Training equivalence (6 rounds):** max weight drift `7.71e-07`, max test accuracy gap `0.0` (`0.5067` plain vs. `0.5067` FHE).
- **CKKS parameter profiles (128-bit security bound):**
  - `precise`: `log2(q)=200 <= 218`, sum-then-scale error `1.10e-08`
  - `lean`: `log2(q)=160 <= 218`, sum-then-scale error `8.80e-09`
  - `compact`: `log2(q)=106 <= 109`, sum-then-scale error `5.84e-05` (below 8-bit quantization step `6.6e-04`)

### 2.2 Client-Level Differential Privacy (`docs/PRIVACY_GUARANTEES.md`)
- Subsampled Gaussian mechanism under Poisson client sampling (`q = participation`), L2 update clipping (`C`), distributed per-node Gaussian noise calibrated to `sigma * C / sqrt(m_min)`, fixed denominator `m_hat = q * population`, and a release gate requiring at least `m_min` contributors.
- RDP accountant (`orders = 2..256`) cross-checked against Google `dp_accounting` (`abs err <= 4.78e-05` on reference cases).

### 2.3 Byzantine Fault Tolerance (`docs/BYZANTINE_DESIGN.md`)
- Encrypted updates are grouped into random buckets (`bucket_size >= 2` in `fhe` mode) using a secret server seed, summed homomorphically, and scored by randomly drafted validators on local validation data using median-over-validators robust statistics (validation loss delta, log-norm, cosine similarity).
- Persistent outliers across rounds (`obs >= 5`, `mean >= 3.0`, `ban_z >= 4.0`) are permanently banned (`HTTP 403`).

---

## 3. Benchmark Results (`reports/benchmark/benchmark_report.md`)

Setup: `synthetic` dataset, 100 nodes (`phone=0.55`, `iot=0.40`, `gateway=0.05`), Dirichlet `alpha=0.2` (measured non-IID score `0.417`), 25 rounds, 30% participation, `lr=0.1`. Target accuracy = `0.751` (`0.9 x` plain FedAvg final accuracy).

### 3.1 Centralized vs. Federated & Compression Overhead

| Scenario | Final Accuracy | Rounds to Target | Upload / Node / Round | Upload MB to Target |
|---|---:|---:|---:|---:|
| Centralized baseline | 0.938 | 1 epoch | — | — |
| FedAvg (plain) | 0.835 | 12 | 36 KB | 11 MB |
| FedAvg (FHE `precise`) | 0.835 | 12 | 663 KB (18.3x) | 207 MB |
| FedAvg (FHE `compact` + 8-bit) | 0.824 | 12 | 255 KB | 80 MB |
| FedAvg (FHE `compact` + 50% sparse + 8-bit) | 0.790 | 16 | 170 KB | 72 MB |
| FedAvg (FHE `compact` + 25% sparse + 8-bit) | 0.739 | — | 85 KB (7.8x cut) | — |

### 3.2 Privacy–Utility Trade-off & Swarm Scaling (`delta = 1e-5`, `C = 0.6`)

- At **100 nodes** (`q=0.30`): `sigma=0.3 -> eps=227.7 (acc 0.674)`, `sigma=0.6 -> eps=31.6 (acc 0.644)`, `sigma=1.0 -> eps=12.4 (acc 0.554)`, `sigma=1.5 -> eps=6.3 (acc 0.437)`.
- At **400 nodes** (`q=0.075`, same ~30-node expected cohort, `sigma=1.0`): `eps` drops from **12.4** to **3.7** at comparable utility (`0.540` vs. `0.554`).
- Empirical loss-threshold MIA measures AUC ~ `0.50` (`0.495` without DP, `0.499` with DP `sigma=1.0`) because the small MLP barely overfits; formal `(epsilon, delta)` is the operative guarantee.

### 3.3 Byzantine Screening Under Encryption (15% Attackers, FHE `lean`)

| Scenario | Final Accuracy | Banned | Ban Precision | Ban Recall |
|---|---:|---:|---:|---:|
| Clean swarm (BFT off / on) | 0.799 / 0.800 | 0 / 0 | — | — |
| 15% label-flip (BFT off -> on) | 0.599 -> **0.760** | 10 | 0.80 | 0.53 |
| 15% sign-flip (BFT off -> on) | 0.488 -> **0.682** | 5 | 1.00 | 0.33 |

---

## 4. Explicit Limitations & Non-Guarantees

1. **Shared CKKS secret key:** All simulated edge nodes hold the same secret key; production deployments require threshold/multi-party homomorphic encryption.
2. **Metadata visibility:** Sample counts, participation timing, validation metrics, and ciphertext sizes are visible to the aggregator.
3. **Not a zero-knowledge proof:** FHE hides individual updates from the aggregator but does not prove honest local training.
4. **Validator bucket view:** Validators decrypt bucket sums of `g` updates (weaker DP noise than the global aggregate) and stealthy norm-matched attacks are harder to detect than boosted attacks.
5. **Lab transport:** HTTP + bearer token + HMAC should be wrapped in TLS with per-device credentials outside a lab environment.
