## What & why
<!-- Summarize the change -->

## Type
- [ ] feat  - [ ] fix  - [ ] docs  - [ ] test  - [ ] refactor  - [ ] ci

## Checklist
- [ ] `ruff check .` and `pytest -m "not integration"` pass locally inside `swarmshield-week1-4/`
- [ ] No secrets / key material / raw datasets committed
- [ ] Docs updated if behaviour changed

## Cryptography changes (touches `swarm/crypto/**`, `swarm/security.py`)
- [ ] `python scripts/validate_encrypted_aggregation.py` passes (attach `reports/*.md`)
- [ ] Aggregator still never receives the secret key (blindness check green)
