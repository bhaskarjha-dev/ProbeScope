.PHONY: setup check test data repro-first eval probes

MODEL ?= gemma-3-1b-it
SEEDS ?= 42,1337,2026
LIVE ?= 0

setup:
	uv sync --dev --python 3.13

test:
	uv run --no-sync pytest tests/ -v

check:
	uv run --no-sync ruff check src tests scripts
	uv run --no-sync ruff format --check src tests scripts
	uv run --no-sync pyrefly check
	uv run --no-sync probescope check-hygiene
	uv run --no-sync pytest tests/ -v

data:
	uv run --no-sync probescope data

repro-first:
	uv run --no-sync probescope repro-first --live $(LIVE)

eval:
	uv run --no-sync probescope eval --model $(MODEL) --live $(LIVE)

probes:
	uv run --no-sync probescope probes --model $(MODEL) --seeds $(SEEDS) --live $(LIVE)
