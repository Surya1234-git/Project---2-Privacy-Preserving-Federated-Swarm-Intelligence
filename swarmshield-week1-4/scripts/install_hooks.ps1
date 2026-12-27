$ErrorActionPreference = "Stop"

$RepoRoot = (git rev-parse --show-toplevel).Trim()
$HooksPath = Join-Path $RepoRoot "swarmshield-week1-4/.githooks"

if (-not (Test-Path $HooksPath)) {
    throw "Hooks directory not found at $HooksPath"
}

git -C $RepoRoot config core.hooksPath "swarmshield-week1-4/.githooks"
Write-Host "Git hooks configured via core.hooksPath = swarmshield-week1-4/.githooks"
