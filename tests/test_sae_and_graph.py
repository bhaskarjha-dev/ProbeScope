"""Tests for published Gemma Scope 2 JumpReLU SAE loader/analyzer and circuit-tracer graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from probescope.data.corpus import build_matched_corpus
from probescope.data.fixtures import generate_planted_activations
from probescope.graph import run_attribution_graph
from probescope.sae import analyze_sae_features, build_synthetic_sae, run_sae_analysis


def test_jumprelu_sae_threshold_and_selectivity(tmp_path: Path) -> None:
    records, _ = build_matched_corpus(out_dir=tmp_path / "data", n_pairs=30)
    bundle = generate_planted_activations(records, layers=(7, 13), d_model=32, seed=42)
    sae = build_synthetic_sae(d_model=32, d_sae=64, true_direction=bundle.true_direction, layer=13)

    x_t = torch.from_numpy(bundle.acts_by_layer[13]).float()
    z = sae.encode(x_t)
    # JumpReLU must enforce zero below threshold and exact identity above threshold
    positive_vals = z[z > 0]
    assert torch.all(positive_vals > 0.35)

    summary = analyze_sae_features(sae, bundle.acts_by_layer[13], bundle.behavioural_labels)
    assert summary["top_feature_auroc"] > 0.75
    assert summary["top_features"][0]["feature_id"] in {0, 1}
    assert np.isfinite(summary["fvu"])


def test_offline_sae_and_attribution_graph_outputs(tmp_path: Path) -> None:
    sae_res = run_sae_analysis(live=False, out_dir=tmp_path / "sae")
    assert sae_res.gemma_scope_2 is not None
    assert sae_res.gemma_scope_2["custom_saelens_training"] is False

    graph_res = run_attribution_graph(live=False, out_dir=tmp_path / "att")
    assert (tmp_path / "att" / "graph.json").exists()
    assert graph_res.circuit_tracer is not None
    assert len(graph_res.circuit_tracer["limits"]) >= 2
