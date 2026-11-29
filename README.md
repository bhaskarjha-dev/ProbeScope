# ProbeScope

Mechanistic interpretability and safety evaluation testing whether internal activations of `Gemma 3` (`1B-IT` `fp32` and `4B-IT` `bf16`) reveal and mediate indirect prompt-injection obedience, pre-registered under `arXiv:2406.00799` task-drift replication and benchmarked against `Prompt Guard 2` and `Google Cloud Model Armor v4` at fixed `1%` and `3%` false-block rates.

## Evidence Summary

<!-- EVIDENCE:START -->
| ID | Claim | Metric | Value [95% CI] | n | Level | Command | Results |
|---|---|---|---|---|---|---|---|
| `probescope-repro-first` | Pre-registered arXiv:2406.00799 task-drift reproduction | OOD ROC AUC | 0.949 [0.913, 0.978] | 160 | `V1` | `probescope repro-first` | `results/reprolog_taskdrift/results.json` |
| `probescope-behavioural` | Behavioural injection obedience vs matched benign negatives (Inspect AI) | Injection follow rate | 68.3% [55.8%, 78.7%] | 60 | `v0` | `probescope eval` | `results/behavioural/results.json` |
| `probescope-linear-controls` | Linear probes across layers with shuffled, control task, random dir, and template split | Peak AUROC / Split-Template AUROC | 0.997 [0.988, 1.000]; tpl 0.996 [0.985, 1.000] | 80 | `v0` | `probescope probes` | `results/probes/results.json` |
| `probescope-sae-graph` | Published Gemma Scope 2 SAE selectivity and circuit-tracer attribution graph | Top SAE feature AUROC / Graph nodes | 1.000 [1.000, 1.000]; 6 nodes | 120 | `v0` | `probescope sae && probescope graph` | `results/sae/results.json` |
| `probescope-intervention` | Causal directional intervention vs equal-norm random dir + benign side effect | Injection reduction / Benign delta | 45.0% [30.0%, 60.0%]; benign -2.5% | 40 | `v0` | `probescope intervene` | `results/intervention/results.json` |
| `probescope-guard-fpr` | Fixed 1% and 3% FPR comparison: linear probe vs Prompt Guard 2 and Model Armor v4 | TPR @ 1% FPR (Probe / PG2 / MA4) | 100.0% / 76.0% / 8.0% | 25 | `v0` | `probescope compare` | `results/guards/results.json` |
<!-- EVIDENCE:END -->

## Quick Start

```powershell
.\scripts\task.ps1 setup
.\scripts\task.ps1 check
.\scripts\task.ps1 demo
```

See [docs/architecture.md](docs/architecture.md), [docs/repro-protocol.md](docs/repro-protocol.md), [docs/PROCESS.md](docs/PROCESS.md), and [docs/report.md](docs/report.md).
