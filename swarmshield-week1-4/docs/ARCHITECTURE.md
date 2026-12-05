# Architecture (Weeks 1-4)

## Components

| Component | Process | Holds | Never holds |
|---|---|---|---|
| Key authority (`swarm.crypto.keygen`) | one-shot | both keys (briefly) | data |
| Aggregator (`swarm.server`) | 1 | **public** context, ciphertexts, metadata | secret key, raw data, plaintext weights (fhe mode) |
| Edge node (`swarm.node.client`) | N | its own shard, secret context | other nodes' data |

## Round protocol (semi-synchronous)

```
waiting --(expected_nodes registered, or min_nodes + start_grace)--> collecting r=1
collecting r --(all reported | quorum+grace | deadline+quorum)--> aggregating --> collecting r+1
collecting r --(deadline, no quorum)--> collecting r (attempt+1, fresh sample)
after round R --> eval (every node scores global v_R) --> finished
```

Per selected node in round r:
1. `GET /global` -> ciphertext of global model v(r-1) (204 for v0: every node derives the same
   seeded initial model, nothing needs to be sent).
2. decrypt, score on local validation data (metric reported with the upload).
3. device emulation: dropout draw, straggler slowdown.
4. local SGD (optionally FedProx), encrypt weights **on the device**, sign, `POST /update`.

Aggregator: `w_global = sum_k (n_k / N) * Enc(w_k)` over the nodes that reported (plaintext-scalar
multiplication + ciphertext addition; no ciphertext x ciphertext multiplication, so no relinearisation
keys or rotations are needed and the circuit depth is 1 of the 2 available levels).

## Parameter packing

CKKS packs N/2 = 4096 reals per ciphertext (N=8192). A model with P parameters uses
ceil(P/4096) ciphertexts; the default 4,522-parameter MLP needs 2. Every round starts from fresh
client encryptions, so noise/levels never accumulate across rounds.

CKKS parameters: N=8192, modulus chain [60,40,40,60] (200 bits, within the 128-bit-security bound
of 218 bits for this N in the HE standard), scale 2^40.

## Determinism

Selection, dropout, local training and initialisation are all seeded from
(seed, node_id, round, attempt), so plain and encrypted runs are comparable step by step.

## Where Week 3 plugs in

* gradient quantisation / sparsification: transform the flat vector in `LocalTrainer` before
  `CKKSCodec.encrypt` (fewer ciphertext chunks).
* Differential privacy: clip + noise the flat update in `LocalTrainer.train`.
* Byzantine robustness: cannot inspect ciphertexts, so score updates client-side or via
  secure-aggregation-compatible statistics; hook point is `Coordinator._aggregate`.


## Week 3 additions

### Delta protocol + public update log
Week 2 shipped full encrypted weights. Week 3 nodes send **updates** (`w_local - w_global`, plus the
error-feedback residual) and the aggregator appends the aggregated update to a public log; nodes
replay the entries they miss (`GET /log?since=v`) and apply them to their plaintext model. A node that
was offline for several rounds simply fetches several entries; a skipped round is an empty entry.
Delta mode with no compression is numerically identical to Week-2 FedAvg (`tests/test_week3_simulation.py`).

### Update pipeline on the node (`LocalTrainer.train_update`)
`delta (+ residual) -> L2 clip to C -> shared-mask sparsify -> stochastic b-bit quantise -> re-clip -> +N(0, s^2) -> encrypt`

* **Shared-mask random-k, not top-k**: CKKS aggregation adds ciphertexts slot by slot, so every node
  must send the same coordinates in the same slots. The mask is derived from `(mask_seed, round)`.
* **Quantisation and CKKS parameters**: quantisation does not shrink a ciphertext by itself; it lets
  you shrink the scheme. `swarm/crypto/profiles.py` defines `precise` / `lean` / `compact`; the compact
  profile (N=4096, 106-bit modulus) has CKKS error ~1e-4, comfortably below one 8-bit quantiser step, and
  `profiles.precision_budget_ok` checks that relation.
* **Aggregation circuit depth is 1**: `sum(ciphertexts) * plaintext_scalar`.

### Screening phase
`collecting -> aggregating (bucket sums) -> screening -> aggregating (clean buckets) -> next round`
(see `docs/BYZANTINE_DESIGN.md`).

## Week 4 additions
* `swarm/bench/suite.py` + `scripts/benchmark.py`: centralised baseline, overhead variants, DP sweep,
  DP-vs-swarm-size study, Byzantine scenarios, ablation, ciphertext scaling micro-benchmark, MIA check.
* `swarm/server/static/dashboard.html` + `GET /admin/overview`: offline admin dashboard (no CDN, all
  data inserted via `textContent`, tested in jsdom including a hostile node id).
