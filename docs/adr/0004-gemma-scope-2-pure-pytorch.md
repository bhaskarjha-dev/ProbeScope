# ADR 0004: Pure-PyTorch Published `Gemma Scope 2` JumpReLU Loader

- Status: Accepted
- Date: 2025-12-23

## Context

ProbeScope analyzes sparse features from published `Gemma Scope 2` dictionaries (`google/gemma-scope-2-1b-it` and `google/gemma-scope-2-4b-it`) without training custom sparse autoencoders.

## Decision

Load `config.json` and `params.safetensors` directly via `huggingface_hub` and `safetensors.torch` using a pure-PyTorch JumpReLU module (`W_enc`, `b_enc`, `threshold`, `W_dec`, `b_dec`) aligned to `TransformerBridge` residual-stream hooks (`hook_resid_post`), with zero `SAELens` training dependency.

## Consequences

- Eliminates unnecessary training dependencies and keeps the environment minimal and reproducible.
- Supports direct extraction of top differential features with Benjamini-Hochberg FDR correction and documented site coverage limits.
