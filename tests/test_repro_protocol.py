"""Tests for pre-registered ReproLog protocol, TaskTracker reproduction, and ancestry gates."""

from __future__ import annotations

import subprocess
from pathlib import Path

from probescope.repro.protocol import (
    PreRegClaim,
    evaluate_claim_verdict,
    load_repro_manifest,
    verify_pre_registration_ancestry,
)
from probescope.repro.tasktracker import build_tasktracker_pairs, run_taskdrift_repro


def test_manifest_loads_and_has_deviations() -> None:
    manifest = load_repro_manifest()
    assert manifest.paper_arxiv == "2406.00799"
    assert manifest.pre_registration_status == "committed"
    assert len(manifest.claims) >= 2
    assert len(manifest.deviations) >= 1


def test_verdict_rules() -> None:
    claim = PreRegClaim(
        id="c1",
        description="test",
        metric="roc_auc",
        paper_reported_value=0.99,
        tolerance_rule="threshold",
        threshold=0.90,
    )
    assert (
        evaluate_claim_verdict(claim, 0.95, 0.91, 0.98, has_explained_deviations=True)
        == "replicated"
    )
    assert (
        evaluate_claim_verdict(claim, 0.92, 0.88, 0.96, has_explained_deviations=True)
        == "gap-explained"
    )
    assert (
        evaluate_claim_verdict(claim, 0.70, 0.62, 0.78, has_explained_deviations=True)
        == "not_replicated"
    )


def test_offline_taskdrift_repro(tmp_path: Path) -> None:
    pairs = build_tasktracker_pairs(n_train=100, n_val=40, n_test=80, seed=7)
    assert len(pairs) == 220
    res = run_taskdrift_repro(
        live=False,
        seed=7,
        out_dir=tmp_path / "repro_out",
        doc_path=tmp_path / "repro.md",
    )
    auc = next(m for m in res.metrics if m.name == "ood_roc_auc")
    assert auc.value > 0.85
    assert (tmp_path / "repro_out" / "results.json").exists()
    assert (tmp_path / "repro.md").exists()


def test_ancestry_gate_blocks_out_of_order_probe_commit(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)

    (tmp_path / "manifests").mkdir()
    (tmp_path / "results" / "probes").mkdir(parents=True)
    (tmp_path / "results" / "reprolog_taskdrift").mkdir(parents=True)

    (tmp_path / "results" / "probes" / "results.json").write_text("{}", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "probes first"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL
    )

    (tmp_path / "manifests" / "repro_taskdrift.yaml").write_text(
        Path("manifests/repro_taskdrift.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "results" / "reprolog_taskdrift" / "results.json").write_text(
        "{}", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "manifest later"],
        cwd=tmp_path,
        check=True,
        stdout=subprocess.DEVNULL,
    )

    ok, msg = verify_pre_registration_ancestry(tmp_path)
    assert not ok
    assert "ancestry" in msg.lower() or "postdates" in msg.lower()
