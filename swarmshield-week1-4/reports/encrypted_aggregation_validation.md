# Encrypted aggregation - validation report

**Overall: PASS**

## PASS - homomorphism: Dec(sum p_k Enc(w_k)) == sum p_k w_k

- **worst_relative_err**: `4.3780917646785156e-07`
- **tolerance**: `1e-05`

| dim | magnitude | clients | chunks | max abs err |
|---|---|---|---|---|
| 10 | 0.001 | 2 | 1 | 3.31e-09 |
| 10 | 0.001 | 7 | 1 | 1.05e-08 |
| 10 | 1.0 | 2 | 1 | 2.59e-07 |
| 10 | 1.0 | 7 | 1 | 8.41e-08 |
| 10 | 10.0 | 2 | 1 | 2.19e-06 |
| 10 | 10.0 | 7 | 1 | 1.99e-06 |
| 4522 | 0.001 | 2 | 2 | 1.57e-08 |
| 4522 | 0.001 | 7 | 2 | 3.25e-08 |
| 4522 | 1.0 | 2 | 2 | 4.38e-07 |
| 4522 | 1.0 | 7 | 2 | 2.19e-07 |
| 4522 | 10.0 | 2 | 2 | 3.66e-06 |
| 4522 | 10.0 | 7 | 2 | 2.42e-06 |

## PASS - algebraic laws of encrypted FedAvg

- **max_abs_errors**:
  - order_invariance: `0.0`
  - idempotence: `5.935082478814024e-07`
  - linearity: `7.364948023669271e-08`
  - dropout_renormalisation: `3.5433200329393344e-07`
- **tolerance**: `4e-05`

## PASS - aggregator blindness & input hardening

- **checks**:
  - public context has no secret key: `True`
  - aggregator context cannot decrypt: `True`
  - aggregator refuses secret context: `True`
  - EncryptedAggregator refuses secret context: `True`
  - public blob smaller than secret blob: `True`
  - rejects garbage bytes: `True`
  - rejects wrong chunk count: `True`
  - rejects truncated ciphertext: `True`
  - ciphertext bytes do not contain the plaintext: `True`

## PASS - training equivalence: plain FedAvg vs encrypted FedAvg

- **rounds**: `6`
- **max_weight_drift**: `7.70538800543008e-07`
- **max_test_acc_gap**: `0.0`
- **final_acc_plain**: `0.5066666666666667`
- **final_acc_fhe**: `0.5066666666666667`

## PASS - CKKS profiles: security bound, sum-then-scale, quantisation precision budget

- **rejects_insecure_parameters**: `True`
- **measurements**:
  - precise: log2(q)=200 <= 218, sum-then-scale err: `1.1019623040453563e-08`
  - lean: log2(q)=160 <= 218, sum-then-scale err: `8.798278959554207e-09`
  - compact: log2(q)=106 <= 109, sum-then-scale err: `5.8359401640097064e-05`
  - compact: ckks error vs 8-bit quant step: `1.1e-04 vs 6.6e-04`

## PASS - differential privacy: accountant vs reference, aggregate noise >= sigma*C

- **accountant_abs_err_vs_reference**:
  - q=0.01 sigma=1.1 T=1000: `9.181955064496705e-06`
  - q=0.3 sigma=1.0 T=30: `3.0002676947304963e-06`
  - q=0.1 sigma=2.0 T=100: `4.782183248908112e-05`
- **aggregate_noise_std_target**: `0.78`
- **aggregate_noise_std_measured**:
  - 10: `0.7766670909794933`
  - 25: `1.2291031088982682`

## PASS - cost of encryption (informational)

- **n_params**: `4522`
- **ciphertext_chunks**: `2`
- **ciphertext_bytes**: `662812`
- **plaintext_bytes**: `36176`
- **expansion_factor**: `18.3218708536046`
- **encrypt_s**: `0.011719899997842731`
- **decrypt_s**: `0.0033117000020865817`
