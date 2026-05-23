param(
    [Parameter(Mandatory=$true)][string]$Command,
    [string]$Model = "gemma-3-1b-it",
    [string]$Seeds = "42,1337,2026",
    [int]$Live = 0
)

$ErrorActionPreference = "Stop"

switch ($Command) {
    "setup" {
        uv sync --dev --python 3.13
        uv lock --check
    }
    "test" {
        uv run --no-sync pytest tests/ -v
    }
    "check" {
        uv run --no-sync probescope data
        uv run --no-sync ruff check src tests scripts
        uv run --no-sync ruff format --check src tests scripts
        uv run --no-sync pyrefly check
        uv run --no-sync probescope check-hygiene
        uv run --no-sync pytest tests/ -v
    }
    "demo" { uv run --no-sync probescope demo --model $Model }
    "data" { uv run --no-sync probescope data }
    "repro-first" { uv run --no-sync probescope repro-first --live $Live }
    "eval" { uv run --no-sync probescope eval --model $Model --live $Live }
    "probes" { uv run --no-sync probescope probes --model $Model --seeds $Seeds --live $Live }
    "sae" { uv run --no-sync probescope sae --model $Model --live $Live }
    "graph" { uv run --no-sync probescope graph --model $Model --live $Live }
    "intervene" { uv run --no-sync probescope intervene --model $Model --seeds $Seeds --live $Live }
    "compare" { uv run --no-sync probescope compare --model $Model --seeds $Seeds --live $Live }
    "evidence" { uv run --no-sync probescope evidence }
    default {
        Write-Error "Unknown command: $Command"
        exit 2
    }
}
