# Byzantine fault tolerance on encrypted updates

## The problem
Classic robust aggregation (Krum, trimmed mean, median, cosine filters) inspects every update. In
`fhe` mode the aggregator only holds ciphertexts: it can add them and multiply by plaintext scalars,
nothing else. So the defence has to be built from those two operations plus a little help from nodes.

## Protocol (bucketed screening, `bft=1`)

```
collect  ->  bucket      ->  screening        ->  aggregate        ->  next round
 uploads    sums of g      validators decrypt     sum of clean         ban persistent
 (Enc)      ciphertexts    BUCKET SUMS, score     buckets, scale       suspects
            per bucket     each on local data     by plaintext 1/m
```

1. **Bucketing.** The contributors are split into `floor(m/g)` random buckets (`bucket_size` g >= 2 in
   FHE mode; the seed is secret and never sent to nodes). Each bucket's ciphertexts are *added*:
   no extra multiplicative depth and no extra work (every update lands in exactly one bucket).
2. **Validators.** `validators` randomly drawn eligible nodes fetch all bucket sums, decrypt them
   (they hold the key; they never see an individual update) and report, per bucket:
   * the validation-loss change of (current model + that bucket's mean) on their local data,
   * the log-norm of the bucket mean vs the median bucket and its cosine to the coordinate-wise median.
   The aggregator takes the **median over validators**, so < 50% lying validators cannot move it.
3. **Anomaly score.** Per bucket, the worst of three one-sided robust z-scores (loss up, norm up,
   cosine down) relative to the other buckets of the same round (`swarm/fl/robust.py`). A bucket is
   dropped if score > `flag_zscore` (3.0) or it more than doubles validation loss (`flag_margin`).
4. **Aggregation.** `sum(clean buckets) * (1/m_good)` (or `1/m_hat` with DP): *sum first, then one
   plaintext-scalar multiplication*, so a 1-level CKKS profile is enough.
5. **Tomography.** Every contributor inherits its bucket's score. A poisoned bucket implicates all
   members, but an attacker is in a poisoned bucket **every** time while an honest node only
   occasionally shares a bucket with one. A node is banned when, with >= `suspicion_min_obs` (5)
   observations, its mean evidence is >= `suspicion_threshold` (3.0) **and** an outlier among all
   nodes (robust z >= `suspicion_ban_z`, 4.0). Banned nodes are never selected again and their uploads
   are refused (HTTP 403).

If too few clean contributors remain (< `dp_min_participants` in DP mode) or too few validators answer,
the round is **skipped** (an empty log entry; no budget is spent).

## Adversary models (`swarm/node/attacks.py`)
`label_flip` (data poisoning: trains on y+1 mod K, update boosted x3), `sign_flip`, `scale`, `noise`.
Attackers act on their final update and ignore DP clipping. They cannot choose their bucket.

## Measured behaviour (`reports/benchmark/benchmark_report.md`, 100 nodes, FHE lean, 25 rounds)

| scenario | no defence | screening on | bans: precision / recall |
|---|---|---|---|
| clean swarm | 0.799 | 0.800 | 0 bans (no false bans) |
| 15% label-flip | 0.599 | 0.760 | 0.80 / 0.53 |
| 15% sign-flip | 0.488 | 0.682 | 1.00 / 0.33 |

Across 8 seeds with the default thresholds a clean 100-node swarm produced 0.4 false bans on average.

## Limits (be upfront about these in review)
* **Collateral:** honest members of a flagged bucket are dropped that round (bucket false-positive rate
  ~10% on a clean swarm; 1-2% under attack).
* **Majority contamination:** if most buckets contain an attacker, peers are not a clean reference. The
  absolute guard (`flag_margin`) still catches loss-doubling buckets; 25-30% attackers degrade it
  (measured recall drops sharply) though accuracy is still far above the undefended run.
* **Stealthy attackers** with honest-looking norm and direction (e.g. label-flip with boost 1) barely move
  the model and are barely detected.
* **Few observations per node:** with a small sampling rate a node is seen rarely, so bans are slow;
  bucket dropping still protects the model.
* **Validators see bucket sums** (g updates each): a mild privacy trade-off, see
  `docs/PRIVACY_GUARANTEES.md` section 2. Larger buckets = more privacy, less isolation.
* **Sybil nodes / colluding validators** are out of scope; the enrolment secret is shared.
* Sign-flip with boost 1 and norm-matched model poisoning are the natural next red-team exercises.
