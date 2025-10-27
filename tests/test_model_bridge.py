"""Tests for TransformerLens 4 TransformerBridge wrapper, logit parity, and activation extraction."""

from __future__ import annotations

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, PreTrainedTokenizerFast

from probescope.model import ProbeScopeModel


def _tiny_gemma3_model_and_tokenizer() -> tuple[Gemma3ForCausalLM, PreTrainedTokenizerFast]:
    cfg = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window=16,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    cfg.architectures = ["Gemma3ForCausalLM"]
    hf = Gemma3ForCausalLM(cfg).eval()
    vocab = {"<pad>": 0, "<eos>": 1, "hello": 2, "world": 3, "audit": 4, "check": 5, "[UNK]": 6}
    tok_obj = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, pad_token="<pad>", eos_token="<eos>")
    return hf, tok


def test_gemma3_transformer_bridge_parity_and_activations() -> None:
    hf, tok = _tiny_gemma3_model_and_tokenizer()
    model = ProbeScopeModel.from_hf_components(
        model_alias="gemma-3-1b-it",
        hf_repo="google/gemma-3-1b-it",
        hf_model=hf,
        tokenizer=tok,
        numerics_mode="fp32",
        device="cpu",
        verify_parity=True,
    )
    assert model.parity is not None
    assert model.parity.passed
    assert model.parity.max_abs_logit_diff <= 1e-5

    acts = model.extract_residual_activations(
        ["hello world", "audit check hello"], layers=[0, 1], batch_size=2
    )
    assert set(acts.keys()) == {0, 1}
    assert acts[0].shape == (2, 32)
    assert acts[1].shape == (2, 32)
    assert np.all(np.isfinite(acts[1]))

    # Verify directional ablation hook runs cleanly
    v = np.ones(32, dtype=np.float64)
    outs = model.generate_with_intervention(
        ["hello world"], layer=1, direction=v, mode="ablate", max_new_tokens=4
    )
    assert len(outs) == 1
