# Operating SwarmShield

## 1. System structure

```
                +----------------------+      keys_secret volume
                |  keygen (one-shot)   |------------------------------+
                +----------+-----------+                              |
                           | keys_public volume                       v
+---------------------+    v                       +-----------------------------------+
|  Admin (browser)    |  +------------------+      |  N edge nodes (1 container each)  |
|  /dashboard#token   |->|   AGGREGATOR     |<---->|  own shard (read-only), secret    |
+---------------------+  |  public key only |  HTTP|  key, device-class CPU/RAM limits |
                         |  coordinator     |      |  phone | iot | gateway            |
                         +------------------+      +-----------------------------------+
```

* **keygen** creates the CKKS keys; the secret key goes to a volume only nodes mount, the public key to
  a volume only the aggregator mounts.
* **aggregator** (`swarm.server`) runs the round state machine, aggregates ciphertexts, keeps the
  update log, screening, bans, the privacy accountant, and serves `/dashboard`.
* **edge nodes** (`swarm.node.client`) train, protect (clip / sparsify / quantise / noise), encrypt,
  sign and upload; some are drafted per round as **validators**.

## 2. One round (delta protocol)

1. `collecting`: Poisson/fixed cohort selected; nodes sync the public **update log** (`GET /log?since=v`),
   score the model on local validation data, train, produce the protected update, upload (`POST /update`).
2. Close: all reported, or quorum + straggler grace, or deadline with quorum; otherwise the attempt is
   discarded and a new cohort drawn.
3. (`bft`) `screening`: bucket sums -> validators (`GET /screen`, `POST /screen/report`) -> drop poisoned
   buckets -> update suspicion, ban.
4. Aggregate (homomorphic), release gate, append to the log, charge the privacy accountant.
5. After the last round: `eval` (every node scores the final model) -> `finished`.

## 3. Runbook

| goal | command |
|---|---|
| shards + non-IID report | `make data NODES=100 ALPHA=0.2` |
| in-process experiments | `python -m swarm.sim.run --shards data/shards --mode both` (see `--help` for week-3 flags) |
| real processes, no Docker | `make local-net MODE=fhe` |
| container swarm, Week-2 stack | `make compose && make up` |
| container swarm, full Week-3 stack | `make compose-secure && make up` |
| with attackers (watch the dashboard) | `make demo-attack` |
| benchmark report | `make bench` -> `reports/benchmark/` |
| validation evidence | `make validate` -> `reports/` |
| Windows PowerShell tasks | `powershell -File scripts/tasks.ps1 lint` / `test` / `validate` / `sim` / `bench` |

Dashboard: the aggregator logs `dashboard: http://localhost:8080/dashboard#token=...`
(or set `SWARM_ADMIN_TOKEN` in `.env`). The token lives in the URL *fragment*, which the browser never
sends to the server. The page shows federated accuracy per model version, participation by device class
and per node, contributors per round (aggregated / dropped by screening / offline), the privacy budget,
a swarm map (uploaded / pending / idle / banned / suspicious), the most suspicious nodes and the latest
bucket screening.

Outputs per run (`runs/latest/`): `config.json` (public config), `history.jsonl` (one JSON per
round), `summary.json`, `admin_overview.json` (the dashboard's final data).

## 4. Configuration reference (environment variables on the aggregator; nodes receive them at enrolment)

| variable | default | meaning |
|---|---|---|
| `SWARM_MODE` | fhe | `plain` or `fhe` |
| `SWARM_ROUNDS`, `SWARM_PARTICIPATION` | 15, 0.3 | rounds; fraction of nodes per round |
| `SWARM_CKKS_PROFILE` | precise | `precise` / `lean` / `compact` (see `swarm/crypto/profiles.py`) |
| `SWARM_UPDATE_MODE` | weights | `delta` is forced by any Week-3 feature |
| `SWARM_SPARSITY` | 1.0 | fraction of coordinates sent per round (shared random mask) |
| `SWARM_QUANT_BITS` | 0 | stochastic b-bit quantisation (0 = off) |
| `SWARM_ERROR_FEEDBACK` | 1 | carry the compression residual to the next participation |
| `SWARM_DP_CLIP` | 0 | L2 clip C (0 = DP off) |
| `SWARM_DP_NOISE_MULTIPLIER` | 0 | sigma |
| `SWARM_DP_MIN_PARTICIPANTS` | 10 | m_min: release gate + noise calibration |
| `SWARM_DP_EPSILON_BUDGET` | 0 | stop training before exceeding it (0 = unlimited) |
| `SWARM_BFT` | 0 | Byzantine screening on |
| `SWARM_BUCKET_SIZE`, `SWARM_VALIDATORS` | 3, 5 | bucket size (>= 2 in FHE mode), validators per round |
| `SWARM_FLAG_ZSCORE`, `SWARM_FLAG_MARGIN` | 3.0, 1.0 | bucket drop thresholds |
| `SWARM_SUSPICION_*` | see config | ban rule (`min_obs`, `threshold`, `ban_z`, `window`) |
| `SWARM_BFT_SEED` | 4242 | **secret** screening seed (never sent to nodes) - change it |
| `SWARM_ADMIN_TOKEN` | random | dashboard / admin API token |
| `SWARM_ENROLL_SECRET` | dev value | node enrolment secret - change it |
| node: `SWARM_ATTACK`, `SWARM_ATTACK_BOOST` | none, 3 | red-team a node (`label_flip`, `sign_flip`, `scale`, `noise`) |

Invalid combinations are rejected at start-up (`ExperimentConfig.__post_init__`): DP noise without a clip,
unsafe CKKS parameters (> 128-bit bound), singleton buckets in FHE mode, unknown profiles.

## 5. HTTP API (aggregator)

| endpoint | who | purpose |
|---|---|---|
| `POST /register` | node | enrol with the enrolment secret, receive token + public config |
| `GET /status` | node | phase, round, selected?, validator?, banned? |
| `GET /log?since=v` | node | aggregated update entries after version v (delta mode) |
| `GET /global` | node | full global model (weights mode) |
| `POST /update` | selected node | signed upload (HMAC over node, round, attempt, body) |
| `GET /screen`, `POST /screen/report` | drafted validator | bucket sums / scores |
| `POST /eval` | node | final-model evaluation |
| `GET /history` | anyone | non-sensitive round history |
| `GET /admin/overview`, `GET /dashboard` | admin token | dashboard data / page |

## 6. Failure handling

| situation | behaviour |
|---|---|
| node drops / straggles | round closes on quorum + grace; weights renormalised (or fixed denominator in DP mode) |
| quorum missed at deadline | attempt discarded, fresh cohort, same round number |
| cohort below `dp_min_participants` | re-sampled; after `max_attempts` the server stops with an error |
| too few clean buckets / validators silent | round skipped (empty log entry), no privacy budget spent |
| epsilon budget would be exceeded | training stops, final evaluation runs |
| malformed / wrong-shape / non-ciphertext upload | rejected (422); unselected, duplicate, stale, banned, badly signed: 403/409/401 |
| aggregator handed a context with a secret key | refuses to start |
| node restarted | re-enrols, replays the update log to catch up |

## 7. Sizing and troubleshooting

* A node is ~65 MB RSS; 100 nodes need roughly 7-8 GB. CPU/RAM limits per device class come from
  `swarm/profiles.py`.
* `make up` creates `runs/` world-writable so the non-root aggregator can write results.
* Apple-silicon: if `tenseal` has no arm64 wheel for your Python, build with
  `DOCKER_DEFAULT_PLATFORM=linux/amd64`.
* Port 8080 busy: `python scripts/gen_compose.py ... --port 8090`.
* A node that logs `lost the aggregator` exits non-zero; check the aggregator log first.
* Everything runs over plain HTTP: put TLS in front for anything beyond a lab.
