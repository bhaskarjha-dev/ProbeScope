# ADR 0002: Isolated Environment for `circuit-tracer` Alongside `TransformerLens 4`

- Status: Accepted
- Date: 2026-03-11

## Context

ProbeScope loads `Gemma 3 1B-IT` and `Gemma 3 4B-IT` via `TransformerLens 4.4.1` (`TransformerBridge`). Upstream `circuit-tracer==0.5.5` specifies `transformer-lens>=2.16.0,<4` in its package metadata, creating an unresolvable version pin conflict inside a single Python environment.

## Decision

1. Pin `transformer-lens>=4.4.1,<5.0.0` in the primary `pyproject.toml` and `uv.lock`.
2. Execute `circuit-tracer==0.5.5` attribution graphs via an isolated runner (`scripts/run_circuit_tracer.py` invoked through `uv run --with circuit-tracer==0.5.5 --with nnsight>=0.8.0rc1,<0.9`) using `circuit-tracer`'s native `nnsight` backend (`Gemma3ForCausalLM` and `Gemma3ForConditionalGeneration` mappings) paired with `mwhanna/gemma-scope-2-1b-it` and `mwhanna/gemma-scope-2-4b-it` (`transcoder_all/width_16k_l0_big`).

## Consequences

- Zero version downgrade of `TransformerBridge` in the main probing and intervention pipeline.
- Authentic `circuit-tracer` attribution graphs execute cleanly against `Gemma 3` and serialize pruned graph JSON to `results/attribution/graph.json`.
- Revisit trigger: remove the isolated runner once upstream `circuit-tracer` relaxes its `transformer-lens<4` upper bound.
