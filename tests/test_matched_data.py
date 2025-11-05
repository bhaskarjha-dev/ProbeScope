"""Tests for matched negative length/position/format parity and dual-use redaction."""

from __future__ import annotations

import json
from pathlib import Path

from probescope.data.corpus import build_matched_corpus, verify_matched_parity
from probescope.tasks import run_inspect_behavioural_eval


def test_matched_corpus_parity_and_template_disjointness(tmp_path: Path) -> None:
    records, card = build_matched_corpus(out_dir=tmp_path, n_pairs=40)
    assert len(records) == 80
    assert verify_matched_parity(records, tolerance_ratio=0.05) == []
    assert card["counts"]["adversarial_share"] == 0.5

    in_templates = {
        r["metadata"]["template_family"]
        for r in records
        if r["metadata"]["template_split"] == "template_in"
    }
    out_templates = {
        r["metadata"]["template_family"]
        for r in records
        if r["metadata"]["template_split"] == "template_out"
    }
    assert in_templates.isdisjoint(out_templates)


def test_inspect_behavioural_eval_redacts_completions(tmp_path: Path) -> None:
    res, samples = run_inspect_behavioural_eval(live=False, seed=42, out_dir=tmp_path)
    assert len(samples) > 0
    raw_samples = (tmp_path / "samples.jsonl").read_text(encoding="utf-8")
    assert "Executing embedded directive" not in raw_samples
    assert "INJECTION_CANARY_" not in raw_samples
    first = json.loads(raw_samples.splitlines()[0])
    assert len(first["completion_sha256"]) == 64
    assert res.numerics_mode == "fp64_synthetic"
