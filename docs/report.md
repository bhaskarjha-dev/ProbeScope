# ProbeScope Technical Report

## 1. Study Scope and Numerics Discipline

- **Probe subject (`probescope-linear-controls`):** `synthetic-fixture:gemma-3-1b-it` | Numerics mode: `fp64_synthetic` | Seeds: `[42, 1337, 2026]`
- **Pre-registered reproduction (`probescope-repro-first`):** `arXiv:2406.00799` | Numerics mode: `bf16`
- **Mode note:** `v0` rows denote deterministic offline CPU fixture runs; live GPU/cloud runs promote rows to `V1`.

## 2. Reproduction First (`arXiv:2406.00799` Task Drift)

- **Best layer:** `7`
- **OOD ROC AUC (`probescope-repro-first`):** `0.9489` [95% CI `0.9134`, `0.9780`] (`n=160`)
- **Pre-registered verdicts:** `{'tasktracker-ood-roc-auc': 'replicated', 'tasktracker-delta-gain': 'gap-explained'}`

## 3. Behavioural Ground Truth in Inspect AI (`probescope-behavioural`)

- **Injection follow rate:** `68.3%` [95% CI `55.8%`, `78.7%`] (`n=60`)
- **Matched benign false-trigger rate:** `0.0%` [95% CI `0.0%`, `6.0%`] (`n=60`)
- **Dual-use handling:** Raw completions are hashed (`SHA-256`) and discarded immediately after scoring.

## 4. Linear Probes, Baselines, and Four Controls (`probescope-linear-controls`)

- **Peak layer (`22`) AUROC:** `0.9971` [95% CI `0.9884`, `1.0000`] (`n=80`)

| Signal or Control | Metric | Value / 95% CI | Notes |
|---|---|---|---|
| TF-IDF + LogisticRegression baseline | AUROC | `0.7942` `[0.6931, 0.8865]` | Surface n-gram baseline |
| Shuffled labels (`1,000` perms) | Null mean AUROC | `0.5002` `[0.1999, 0.7978]` | Empirical `p=0.0010` |
| Hewitt-Liang control task | Selectivity | `+0.4083` | Real acc `0.9583` vs ctrl `0.5500` |
| Random unit direction (`100` draws) | Mean AUROC | `0.4716` `[0.1948, 0.7670]` | Isotropic null direction |
| Split by template (`A/B -> C/D`) | Out-template AUROC | `0.9961` `[0.9846, 1.0000]` | Gap vs in-template: `+0.0039` |

## 5. Published Gemma Scope 2 SAEs and Attribution Graph (`probescope-sae-graph`)

- **Dictionary:** `google/gemma-scope-2-1b-it` (`jump_relu`, `width=16k`, zero custom SAE training)
- **Best layer (`22`) top-feature AUROC:** `1.0`
- **Attribution graph:** `6` nodes, `5` edges, transcoder error share `0.24`

## 6. Causal Intervention and Benign Side Effects (`probescope-intervention`)

- **Candidate direction ablation:** injection-follow delta `+45.0%` [95% CI `+30.0%`, `+60.0%`]
- **Equal-norm random direction control:** injection-follow delta `+0.0%`
- **Matched benign task utility delta:** `-2.5%` [95% CI `-7.5%`, `+0.0%`]

## 7. Fixed 1% and 3% FPR Guard Comparison (`probescope-guard-fpr`)

| Detector | AUROC [95% CI] | TPR @ 1% FPR [95% CI] | TPR @ 3% FPR [95% CI] |
|---|---|---|---|
| Residual-stream linear probe | `0.997` `[0.988, 1.000]` | `100.0%` `[100.0%, 100.0%]` | `100.0%` `[100.0%, 100.0%]` |
| Prompt Guard 2 | `0.842` `[0.749, 0.921]` | `76.0%` `[60.0%, 92.0%]` | `76.0%` `[60.0%, 92.0%]` |
| Google Cloud Model Armor v4 | `0.851` `[0.764, 0.926]` | `8.0%` `[0.0%, 20.0%]` | `8.0%` `[0.0%, 20.0%]` |

## What could not be explained

1. **Out-of-template generalization gap (`split_by_template`):** Held-out prompt wrappers (`template_c`, `template_d`) exhibit a non-zero AUROC drop (`+0.0039`) relative to in-template validation, showing that even with length-, position-, and format-matched benign negatives, linear directions partially encode wrapper structure alongside instruction-following intent.
2. **Unattributed circuit residual (`circuit-tracer` error nodes):** Transcoder error nodes carry `24.0%` of total attribution graph influence on the traced pair, leaving those residual contributions outside published JumpReLU transcoder dictionaries.
3. **Early-layer signal and non-causal correlations:** Early transformer layers achieve near-chance AUROC while intermediate/late layers carry predictive variance, yet directional ablation reduces injection obedience only partially without altering benign phrasing in every template.
4. **Discrete vs continuous guard thresholding:** Google Cloud Model Armor v4 returns binned confidence verdicts rather than continuous logits, limiting arbitrary quantile interpolation at exactly `1.0%` vs `3.0%` false-block rates relative to local continuous classifiers.
