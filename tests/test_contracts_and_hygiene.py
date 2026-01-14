"""Tests for C2/C8 schemas, fail-closed evidence compilation, and repository hygiene."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from probescope.config import CONTRACTS_DIR, ROOT
from probescope.evidence import generate_evidence
from probescope.hygiene import audit_repo_hygiene


def test_repo_hygiene_passes() -> None:
    report = audit_repo_hygiene(ROOT)
    assert report["passed"], f"Hygiene failures: {report['errors']}"


def test_evidence_fails_closed_when_control_missing(tmp_path: Path) -> None:
    # Run offline demo into isolated temp copy structure
    res_dir = tmp_path / "results"
    shutil.copytree(CONTRACTS_DIR, tmp_path / "contracts")
    (tmp_path / "README.md").write_text("# ProbeScope\n", encoding="utf-8")

    # Populate minimal valid results by running demo against real RESULTS_DIR if present,
    # or skip if demo hasn't populated repo results yet
    real_probes = ROOT / "results" / "probes" / "results.json"
    if not real_probes.exists():
        pytest.skip("Run offline demo before testing cloned results mutation")

    shutil.copytree(ROOT / "results", res_dir)
    probe_json = json.loads((res_dir / "probes" / "results.json").read_text(encoding="utf-8"))
    del probe_json["controls"]["split_by_template"]
    (res_dir / "probes" / "results.json").write_text(json.dumps(probe_json), encoding="utf-8")

    with pytest.raises(ValueError, match="split_by_template"):
        generate_evidence(results_dir=res_dir, root_dir=tmp_path)
