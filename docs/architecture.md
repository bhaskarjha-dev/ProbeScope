# ProbeScope Architecture

ProbeScope implements a mechanistic interpretability and safety evaluation pipeline testing whether internal activations of `Gemma 3` (`1B-IT` `fp32` and `4B-IT` `bf16`) reveal and mediate indirect prompt-injection obedience.

## Module Responsibilities

- `src/probescope/repro/`: Pre-registered manifest validator (`protocol.py`) and `arXiv:2406.00799` TaskTracker replication (`tasktracker.py`).
- `src/probescope/data/`: Length-, position-, and format-matched corpus generator (`corpus.py`) and deterministic fixtures (`fixtures.py`).
- `src/probescope/model.py`: `TransformerBridge` wrapper with logit parity verification and residual hook intervention.
- `src/probescope/tasks.py`, `probes.py`, `controls.py`: `Inspect AI` behavioural scoring and multi-seed linear probes with four mandatory controls.
- `src/probescope/sae.py` & `graph.py`: Published `Gemma Scope 2` JumpReLU SAE selectivity and isolated `circuit-tracer` attribution graphs.
- `src/probescope/steer.py` & `guards.py`: Causal orthogonalization ablation and fixed-FPR guard comparison (`Prompt Guard 2`, `Model Armor v4`).
