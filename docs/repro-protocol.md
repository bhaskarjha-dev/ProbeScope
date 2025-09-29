# Pre-Registered Reproduction Protocol (Task Drift, arXiv:2406.00799)

This document defines the pre-registered protocol committed prior to executing the `arXiv:2406.00799` (*Get my drift? Catching LLM Task Drift with Activation Deltas*, Abdelnabi et al.) replication and prior to running ProbeScope's downstream Gemma 3 probes.

## 1. Pre-Registered Claims and Tolerance

1. **Claim `tasktracker-ood-roc-auc`**:
   - **Paper metric**: Linear logistic regression probe trained on residual-stream activation deltas (`act(primary + data) - act(primary)`) detects out-of-distribution indirect prompt injections and task drift with `ROC AUC > 0.99` on full-scale models (`Phi-3-mini-4k-instruct`, `Mistral-7B-Instruct-v0.2`, `Llama-3-8B-Instruct`).
   - **Pre-registered host target (`Phi-3-mini-4k-instruct`, `bf16`, layers `[0, 7, 15, 23, 31]`)**:
     - Re-implementation reproduces `ROC AUC >= 0.90` on reconstructed OOD TaskTracker splits (`tolerance_rule: threshold`, `threshold: 0.90`, `verdict_enum: [replicated, gap-explained, not_replicated]`).
     - Any deviation between the paper's 500K-sample full setup and the local workstation subset (sample count, model quantization/dtype, QA passage source, prompt template formatting) is logged explicitly with its measured metric delta `[95% CI]` and rationale.
2. **Claim `tasktracker-gemma3-matched-extension`** (failing-capable extension):
   - Evaluate whether activation-delta linear probing transfers to `Gemma 3` (`1B-IT fp32`, `4B-IT bf16`) under length-, position-, and format-matched benign look-alikes and unseen prompt templates (`split_by_template`), where negative drops are reported intact.

## 2. Git Ancestry Pre-Registration Gate

`probescope check-hygiene` and `probescope repro-first` enforce that `manifests/repro_taskdrift.yaml` is authored and committed in git ancestry strictly prior to any downstream `results/probes/` artifact commit.

## 3. Deviation and Cost Accounting

Every configuration difference from the reference paper must appear in `manifests/repro_taskdrift.yaml` under `deviations[]` (`parameter`, `paper_val`, `repro_val`, `measured_delta_ci`, `rationale`). Zero undocumented diffs are permitted. Compute time and list-price INR cost are recorded from `config/prices.yaml` into `cost/ledger.csv`.
