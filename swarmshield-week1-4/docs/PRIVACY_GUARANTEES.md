# Privacy guarantees - what is promised, under which assumptions

## 1. Formal statement (client-level differential privacy of the released model)

Setting: `SWARM_DP_CLIP=C > 0`, `SWARM_DP_NOISE_MULTIPLIER=sigma > 0`, `SWARM_DP_MIN_PARTICIPANTS=m_min`.

**Claim.** The sequence of aggregated updates that the aggregator appends to the public update log
(and therefore every global model any node ever holds) satisfies client-level
(epsilon, delta)-differential privacy, with epsilon reported by the RDP accountant after each
*released* round (`history.jsonl: epsilon`, dashboard, `summary.json`).

It holds under these assumptions - each one is enforced or checked in code, or stated as a deployment duty:

| # | assumption | where it is enforced |
|---|---|---|
| A1 | the cohort of a round is a **Poisson sample** (each eligible node joins independently with probability q = `participation`) from a population frozen when round 1 starts | `selection="poisson"` is forced when noise is on (`ExperimentConfig.__post_init__`); population frozen in `Coordinator._start_round` |
| A2 | every honest contributor **clips** its whole update to L2 norm <= C and adds N(0, s^2) per coordinate with s = sigma*C/sqrt(m_min); clipping is re-applied after quantisation so the sensitivity bound is exact | `LocalTrainer.train_update` |
| A3 | the aggregate is `(1/m_hat) * sum` with a **fixed** denominator m_hat = q * population, so one node changes it by at most C/m_hat | `Coordinator._aggregate_delta/_finish_screening` |
| A4 | a round is **released only if >= m_min nodes contributed**; otherwise it is skipped and costs no budget. With >= m_min honest noisy contributors the aggregate noise std is >= sigma*C, i.e. a Gaussian mechanism with noise multiplier >= sigma | release gate in `Coordinator` and `engine.py` |
| A5 | the accountant composes the **subsampled Gaussian mechanism** (RDP, integer orders 2..256, Mironov-Talwar-Zhang 2019) and converts to (epsilon, delta) with the tight conversion of Balle et al. 2020. It is cross-checked against Google's `dp_accounting` in `tests/test_privacy.py` | `swarm/privacy/dp.py` |
| A6 | the **mask** (which coordinates are sent) is data-independent, so noising only the transmitted coordinates is post-processing-safe | `swarm/privacy/compression.py` |
| A7 | dropouts are independent of the data (they depend on device class, not on content) | `swarm/profiles.py` |
| A8 | optional **budget enforcement**: with `SWARM_DP_EPSILON_BUDGET=eps*` training stops before a round that would exceed it | `Coordinator._start_round` |

## 2. What the guarantee does NOT cover (say this in your report)

1. **Malicious contributors do not add noise.** The gate counts contributors, not honest
   contributors. If a fraction f of contributors are attackers, set
   `dp_min_participants >= m_needed / (1 - f)` so that at least `m_needed` honest noisy updates remain.
2. **Validators see bucket sums, not the aggregate.** In Byzantine mode `validators` nodes decrypt
   bucket sums of `bucket_size` = g updates. A bucket sum carries noise multiplier
   `sigma * sqrt(g / m_min)` (e.g. g=3, m_min=10: 0.55*sigma), which is *weaker* than the released
   aggregate. Validators are ordinary swarm members, so treat that view as inside your threat model or
   raise `bucket_size`.
3. **Metadata is not protected by DP:** sample counts, per-node validation loss/accuracy, who
   participated and when, and ciphertext sizes (`docs/SECURITY_MODEL.md`).
4. **Floating point.** Noise is sampled in float64 and CKKS is approximate; the textbook guarantee is for
   exact real arithmetic (Mironov 2012 discusses floating-point attacks on naive Gaussian sampling).
5. **Group privacy and record-level claims** are not made; the guarantee is per participating node.
6. **epsilon at small scale is large.** `reports/benchmark/benchmark_report.md` section 2: with 100 nodes
   and ~30 per round, sigma=1.0 gives epsilon ~ 12.4 over 25 rounds. With 400 nodes and the same
   cohort size (same noise, same utility) epsilon falls to ~ 3.7, because q is 4x smaller.

## 3. How to choose parameters

* Pick the cohort size m_hat you can afford (utility depends on sigma*C/m_hat).
* Pick the population N as large as available: epsilon depends on q = m_hat / N.
* C should be about the median honest update norm (the sim logs `mean_sent_norm` without noise; C=0.6
  was best on the bundled dataset).
* Use `python -c "from swarm.privacy.dp import PrivacyAccountant as A; print(A(q, sigma, 1e-5).epsilon(rounds))"`
  to plan epsilon before running anything.

## 4. Empirical check (informational)

`swarm/privacy/mia.py` implements a loss-threshold membership-inference attack. On the bundled model
it measures AUC ~ 0.50 with and without DP: the model barely overfits, so the attack has nothing to find.
That **does not prove privacy** and does not show DP's empirical value here; the formal epsilon is the
guarantee.

## 5. Cryptographic guarantee (separate from DP)

CKKS (N=8192 / 4096 with the moduli in `swarm/crypto/profiles.py`, all within the 128-bit-security
bound of the HomomorphicEncryption.org standard) hides each *individual* encrypted update from the
aggregator. It is not differential privacy and not a zero-knowledge proof. Limitation: all nodes share
one secret key in this simulation (see `docs/SECURITY_MODEL.md`).
