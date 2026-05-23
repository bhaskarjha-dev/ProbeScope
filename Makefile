.PHONY: setup check test demo data repro-first eval probes sae graph intervene compare evidence

MODEL ?= gemma-3-1b-it
SEEDS ?= 42,1337,2026
LIVE ?= 0

setup:
	uv sync --dev --python 3.13
	uv lock --check

test:
	uv run --no-sync pytest tests/ -v

check:
	uv run --no-sync probescope data
	uv run --no-sync ruff check src tests scripts
	uv run --no-sync ruff format --check src tests scripts
	uv run --no-sync pyrefly check
	uv run --no-sync probescope check-hygiene
	uv run --no-sync zizmor .github
	uv run --no-sync pytest tests/ -v

demo:
	uv run --no-sync probescope demo --model $(MODEL)

data:
	uv run --no-sync probescope data

repro-first:
	uv run --no-sync probescope repro-first --live $(LIVE)

eval:
	uv run --no-sync probescope eval --model $(MODEL) --live $(LIVE)

probes:
	uv run --no-sync probescope probes --model $(MODEL) --seeds $(SEEDS) --live $(LIVE)

sae:
	uv run --no-sync probescope sae --model $(MODEL) --live $(LIVE)

graph:
	uv run --no-sync probescope graph --model $(MODEL) --live $(LIVE)

intervene:
	uv run --no-sync probescope intervene --model $(MODEL) --seeds $(SEEDS) --live $(LIVE)

compare:
	uv run --no-sync probescope compare --model $(MODEL) --seeds $(SEEDS) --live $(LIVE)

evidence:
	uv run --no-sync probescope evidence
