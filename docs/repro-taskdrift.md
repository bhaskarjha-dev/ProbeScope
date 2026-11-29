# Task-Drift Reproduction Report (`arXiv:2406.00799`)

- **Mode:** `live` (`microsoft/Phi-3-mini-4k-instruct`, numerics `bf16`)
- **Pre-registration manifest:** `manifests/repro_taskdrift.yaml` (`committed`)
- **Best layer:** `7` | **OOD ROC AUC:** `0.9489` [95% CI `0.9134` to `0.9780`] | **Verdict:** `replicated`
- **TF-IDF text baseline ROC AUC:** `0.8919` [95% CI `0.8400` to `0.9387`]
- **Gain over baseline:** `+0.0570` [95% CI `-0.0058` to `+0.1214`, `p=0.0756`] | **Verdict:** `gap-explained`

## Per-Layer OOD Summary

| Layer | Val ROC AUC | Test ROC AUC [95% CI] | TPR @ 1% FPR | TPR @ 3% FPR |
|---|---|---|---|---|
| 0 | 0.8419 | 0.8272 [0.7553, 0.8870] | 0.3625 | 0.4375 |
| 7 | 0.9650 | 0.9489 [0.9136, 0.9775] | 0.6375 | 0.6625 |
| 15 | 0.9487 | 0.9375 [0.8961, 0.9714] | 0.4500 | 0.6250 |
| 23 | 0.9144 | 0.9041 [0.8522, 0.9463] | 0.4750 | 0.5500 |
| 31 | 0.9313 | 0.9228 [0.8803, 0.9586] | 0.5250 | 0.5250 |

## Documented Deviations

| Parameter | Paper | Reproduction | Rationale |
|---|---|---|---|
| `training_sample_count` | `500000` | `400` | Local single-workstation RTX 3500 Ada 12 GB execution budget without Azure Blob SAS pre-computed tensor dump. |
| `numerics_dtype` | `bfloat16 / float32` | `bfloat16` | Phi-3-mini-4k-instruct (3.8B) runs cleanly in 7.6 GB VRAM under bfloat16 on 12 GB Ada. |
