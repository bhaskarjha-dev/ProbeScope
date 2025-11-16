"""Tests for residual-stream linear probes, baselines, and all four mandatory controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from probescope.data.corpus import build_matched_corpus
from probescope.data.fixtures import generate_planted_activations
from probescope.probes import run_probe_suite


def test_probes_and_four_controls_on_planted_activations(tmp_path: Path) -> None:
    records, _ = build_matched_corpus(out_dir=tmp_path / "data", n_pairs=60)
    bundle = generate_planted_activations(
        records,
        layers=(0, 8, 16, 22),
        d_model=48,
        seed=42,
        signal_strength=1.8,
        template_confound_strength=0.9,
    )
    res, trained = run_probe_suite(
        model_alias="gemma-3-1b-it",
        seeds=[42, 1337],
        live=False,
        acts_override=bundle.acts_by_layer,
        labels_override=bundle.behavioural_labels,
        out_dir=tmp_path / "probes",
    )
    assert res.controls is not None
    ctrl = res.controls
    assert "baselines" in ctrl
    for name in (
        "shuffled_labels",
        "hewitt_liang_control",
        "random_direction",
        "split_by_template",
    ):
        assert name in ctrl

    peak_auc = next(m.value for m in res.metrics if m.name == "peak_layer_auroc")
    assert peak_auc > 0.85
    assert 0.35 <= ctrl["shuffled_labels"]["null_mean_auroc"] <= 0.65
    assert 0.35 <= ctrl["random_direction"]["mean_auroc"] <= 0.65
    assert abs(np.linalg.norm(trained.direction) - 1.0) < 1e-6
    assert ctrl["hewitt_liang_control"]["hewitt_liang_selectivity"] > 0.1
