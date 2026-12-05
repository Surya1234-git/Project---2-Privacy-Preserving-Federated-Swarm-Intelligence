# Security model

## What the design protects
* **Raw data** stays in the node (per-node shard mounted into exactly one container).
* **Individual model updates** are CKKS ciphertexts; the aggregator has only the public context,
  and the code refuses to start with a secret-key context (`tests/test_crypto.py`,
  `swarm.crypto.validation.check_blindness`).
* **Upload authenticity / replay**: HMAC over node, round, attempt and body.
* **Malformed input**: wrong chunk count, wrong slot length, non-ciphertext bytes, NaN weights,
  plaintext in encrypted mode, duplicate / unselected / stale-round uploads are all rejected
  (`tests/test_server_protocol.py`).

## Added in Week 3 / 4
* **Differential privacy** of the released model, with an RDP accountant, a release gate and an optional
  epsilon budget - formal statement and assumptions in `docs/PRIVACY_GUARANTEES.md`.
* **Byzantine screening on ciphertexts** via bucketed validation - design and limits in
  `docs/BYZANTINE_DESIGN.md`. New trust assumption: validators decrypt *bucket sums* (>= `bucket_size`
  updates), never individual updates; the screening seed is secret.
* **Admin surface**: `/admin/overview` and `/dashboard` need `SWARM_ADMIN_TOKEN`; the token travels in the
  URL fragment/header, never in the query string; node-supplied strings are rendered with `textContent`.
* **CKKS parameter safety**: every profile is checked against the 128-bit-security ceiling for its
  polynomial degree at configuration time.

## What it does NOT protect (be explicit in your report)
1. **Shared secret key.** All nodes hold the same CKKS secret key. A malicious or compromised node
   can decrypt anything encrypted under it. Production fix: threshold / multi-party HE, so no
   single party can decrypt.
2. **Metadata.** The aggregator sees sample counts, loss/accuracy, who participated and when,
   and ciphertext sizes.
3. **Leakage through the aggregate.** Every node decrypts the global model; membership inference on it
   is possible. Differential privacy (Week 3) bounds this; see `docs/PRIVACY_GUARANTEES.md` for the exact
   assumptions and what is not covered (validators' bucket view, metadata, malicious nodes adding no noise).
4. **"Zero-knowledge".** The brief uses this phrase loosely. FHE gives *confidentiality of updates
   from the aggregator*; it is not a zero-knowledge proof system and gives no proof that a node
   trained honestly. Use "the aggregator learns nothing about individual updates" in the report.
5. **Poisoning.** An authenticated node can still upload a malicious (but valid) update. Bucketed
   screening (Week 3) mitigates boosted attacks; stealthy ones are barely detected (`docs/BYZANTINE_DESIGN.md`).
6. **Transport.** Plain HTTP + bearer token + HMAC is lab-grade; add TLS and real enrolment (mTLS or
   per-device credentials) for anything real. The enrolment secret is shared.
7. **CKKS is approximate.** Errors are ~1e-7 relative here (measured), far below SGD noise, but
   results are not bit-exact.

## Security-relevant files (require `crypto-reviewed` label to merge)
`swarm/crypto/**`, `swarm/security.py`, `tests/test_crypto.py`
