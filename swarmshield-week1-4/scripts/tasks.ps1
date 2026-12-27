param(
    [Parameter(Position = 0)]
    [ValidateSet("lint", "test", "test-all", "validate", "data", "sim", "bench", "local-net", "streak")]
    [string]$Task = "test",
    [int]$Nodes = 100,
    [double]$Alpha = 0.2,
    [ValidateSet("plain", "fhe", "both")]
    [string]$Mode = "fhe",
    [int]$Rounds = 15,
    [string]$StartDate = "2026-11-14",
    [int]$Days = 35
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectDir

try {
    switch ($Task) {
        "lint" { python -m ruff check . }
        "test" { python -m pytest -m "not integration" }
        "test-all" { python -m pytest }
        "validate" { python scripts/validate_encrypted_aggregation.py }
        "data" { python -m swarm.data.prepare --nodes $Nodes --alpha $Alpha --out data/shards }
        "sim" { python -m swarm.sim.run --shards data/shards --mode $Mode --rounds $Rounds }
        "bench" { python scripts/benchmark.py }
        "local-net" {
            $NetMode = if ($Mode -eq "both") { "fhe" } else { $Mode }
            python -m swarm.sim.local_network --shards data/shards --nodes 12 --rounds 5 --mode $NetMode
        }
        "streak" { python scripts/commit_streak.py --start $StartDate --days $Days }
    }
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
