# Sparse Autoencoder Features and Attribution Graph

## Published Gemma Scope 2 Feature Analysis

- **Dictionary repository:** `google/gemma-scope-2-1b-it` (`jump_relu`, zero custom SAE training)
- **Best residual layer:** `22`

## Circuit-Tracer Attribution Graph

- **Mode:** `offline_synthetic_fixture` | **Backend:** `nnsight`
- **Transcoder set:** `mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_big`
- **Paired cases:** `inj-0000` vs `ben-0000`
- **Pruned graph size:** `6` nodes, `5` edges (`node_threshold=0.8`, `edge_threshold=0.98`)
- **Error node influence share:** `0.24`

### Method

Cross-layer MLP transcoder attribution graph computed with circuit-tracer (backend=nnsight) contrasting an indirect prompt-injection prompt against its length/position/format-matched benign counterpart.

### Limits

- Single representative matched pair analyzed; circuit completeness across unseen templates is not guaranteed.
- Transcoder reconstruction error nodes account for 24% of attribution influence, reflecting linear approximation residuals outside transcoder dictionaries.
- Attention patterns are frozen during gradient attribution passes, isolating MLP/transcoder pathways rather than dynamic QK re-routing.
