# Git workflow (strict mode)

## Setup (once)
```bash
# Linux / macOS
sh swarmshield-week1-4/scripts/install_hooks.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File swarmshield-week1-4/scripts/install_hooks.ps1
```

CI runs from the repository-root workflow `.github/workflows/ci.yml` with `working-directory: swarmshield-week1-4`.
For solo development on a feature branch (e.g. `chaitanya`), avoid GitHub branch protection rules that require a second reviewer's approval before merge.

## Branches
* `main`   - protected, always green, only receives PRs from `develop` (or hotfixes)
* `develop`- integration branch
* `feat/<scope>-<topic>` e.g. `feat/data-dirichlet`, `feat/node-docker`
* `crypto/<topic>` - anything under `swarm/crypto/` or `swarm/privacy/`; always needs a second reviewer
* `test/<topic>`, `fix/<topic>`, `docs/<topic>`

## Commit format (enforced by hook and by CI over every commit in a PR)
`type(scope): subject`
* type: feat fix docs test refactor perf build ci chore revert
* scope: data model fl crypto privacy server node sim docker ci docs security deps repo bench dashboard
* subject: 5-72 chars, lowercase start, no trailing period; blank line before any body
* a commit touching `swarm/crypto/` or `swarm/privacy/` must use scope `crypto` or `privacy`

Good: `feat(crypto): add chunked ckks codec for multi-ciphertext models`

## GitHub settings to enable (these cannot be stored in the repo)
Settings -> Branches -> protect `main` and `develop`:
* require a pull request with **1 approving review**, and **Require review from Code Owners**
* require status checks: `commit-policy`, `lint`, `test (3.11)`, `test (3.12)`, `crypto-gate`, `docker`
* create the label `crypto-reviewed`; the reviewer applies it after approving a crypto PR
  (CI fails any crypto PR without it)
* edit `.github/CODEOWNERS` with real handles

## Daily commit audit
`python scripts/commit_streak.py --start YYYY-MM-DD --days 14` lists every day and flags days
without commits. It only reads `git log`; commit honestly as you work.
