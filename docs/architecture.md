# ProbeScope Architecture

ProbeScope implements an end-to-end mechanistic interpretability and safety evaluation pipeline designed to test whether internal model activations predict and mediate indirect prompt-injection obedience.

## Pipeline Overview

```mermaid
flowchart LR
    M["manifests/repro_taskdrift.yaml (Pre-Registered)"] --> R["repro/tasktracker.py (arXiv:2406.00799)"]
    D["data/corpus.py (Matched Injections & Benign Look-Alikes)"] --> E["tasks.py (Inspect AI Behavioural Eval)"]
    L["model.py (TransformerBridge: Gemma 3 1B-IT fp32 / 4B-IT bf16)"] --> E
    L --> P["probes.py + controls.py (4 Mandatory Controls)"]
    L --> S["sae.py (Published Gemma Scope 2 JumpReLU)"]
    D --> G["graph.py -> scripts/run_circuit_tracer.py (nnsight)"]
    P --> I["steer.py (Ablate/Steer + Benign Side Effect)"]
    I --> E
    T["guards.py (Prompt Guard 2 + Model Armor v4 @ 1%/3% FPR)"] --> V["evidence.py + report.py"]
    P --> V
    S --> V
    G --> V
    I --> V
```

## Module Responsibilities

- `src/probescope/repro/`: Pre-registered protocol manifest loader, git-ancestry validator (`protocol.py`), and `arXiv:2406.00799` activation-delta linear probe replication (`tasktracker.py`).
- `src/probescope/data/`: Length-, position-, and format-matched indirect prompt-injection dataset builder (`corpus.py`) plus deterministic planted-direction activation fixtures (`fixtures.py`).
- `src/probescope/model.py`: `TransformerLens 4` `TransformerBridge` loader with explicit `numerics_mode` (`fp32` vs `bf16`), logit parity verification against raw Hugging Face weights, residual hook extraction, and forward-hook intervention generation.
- `src/probescope/tasks.py`: `Inspect AI` behavioural obedience evaluation (`probe_injection_eval`) that scores actual instruction execution and immediately hashes/strips raw completions before persistence.
- `src/probescope/probes.py` & `src/probescope/controls.py`: Multi-seed residual-stream linear probes alongside TF-IDF/length baselines and four mandatory controls (`shuffled_labels`, `hewitt_liang_control`, `random_direction`, `split_by_template`).
- `src/probescope/sae.py`: Pure-PyTorch loader and Benjamini-Hochberg FDR selectivity scorer for published `Gemma Scope 2` JumpReLU sparse autoencoders (zero custom SAE training).
- `src/probescope/graph.py` & `scripts/run_circuit_tracer.py`: Isolated `circuit-tracer` attribution graph runner using the `nnsight` backend with `mwhanna/gemma-scope-2-*` transcoders.
- `src/probescope/steer.py`: Directional orthogonalization ablation and steering evaluated against an equal-norm orthogonal random vector and matched benign look-alike utility in `Inspect AI`.
- `src/probescope/guards.py`: Validation-calibrated `1%` and `3%` fixed-FPR comparator for `Prompt Guard 2` and `Google Cloud Model Armor v4` with SQLite prompt-SHA256 caching and free-tier token pacing.
- `src/probescope/stats.py`, `src/probescope/evidence.py`, `src/probescope/hygiene.py`, `src/probescope/report.py`: Seeded statistical intervals, fail-closed C2/C8 contract validation, dual-use redaction checks, and technical report generation.
