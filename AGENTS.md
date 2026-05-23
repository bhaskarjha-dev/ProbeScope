# ProbeScope

Mechanistic interpretability and safety evaluation toolkit applying `TransformerLens 4` (`TransformerBridge`), published `Gemma Scope 2` sparse autoencoders, and `circuit-tracer` attribution graphs to `Gemma 3` (`1B-IT` and `4B-IT`), benchmarked against `Prompt Guard 2` and `Google Cloud Model Armor v4` in `Inspect AI`.

## Commands

- `make setup` / `scripts/task.ps1 setup` -- install locked `uv` environment
- `make check` / `scripts/task.ps1 check` -- run Ruff, Pyrefly, repo hygiene, pre-registration check, and pytest
- `make test` / `scripts/task.ps1 test` -- run offline unit, property, control-task, and contract tests
- `make demo` / `scripts/task.ps1 demo` -- run offline end-to-end pipeline on deterministic fixtures
- `make data` / `scripts/task.ps1 data` -- build matched injection/benign evaluation splits and checksums
- `make repro-first` / `scripts/task.ps1 repro-first` -- run pre-registered `arXiv:2406.00799` task-drift reproduction
- `make eval` / `scripts/task.ps1 eval` -- run `Inspect AI` behavioural evaluation
- `make probes` / `make sae` / `make graph` / `make intervene` / `make compare` -- run pipeline stages
- `make evidence` / `scripts/task.ps1 evidence` -- validate C2/C8 contracts, build `evidence.json`, update `README.md`

## Rules

- Python `>=3.13,<3.15` managed with `uv`, formatted and linted with `ruff`, type-checked with `pyrefly`.
- No `LiteLLM`, `Modal`, `Llama Guard 4`, or custom `SAELens` training.
- Every metric reports sample size `n`, seed(s), numerics mode (`fp32` / `bf16`), and 95% confidence intervals.
- Keep raw model weights, `.safetensors`/`.pt`, `.eval` archives, raw activations, unsafe completions, and secrets out of git.
