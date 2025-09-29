"""Pre-registered reproduction manifest validation and git ancestry enforcement."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from probescope.config import MANIFESTS_DIR, ROOT


class PreRegClaim(BaseModel):
    id: str
    description: str
    metric: str
    paper_reported_value: float
    tolerance_rule: Literal["threshold", "value_band", "null_equivalence"] = "threshold"
    threshold: float
    alpha: float = 0.05


class DeviationEntry(BaseModel):
    parameter: str
    paper_val: str
    repro_val: str
    measured_delta_ci: str | None = None
    rationale: str


class ExtensionSpec(BaseModel):
    name: str
    description: str
    failing_capable: bool = True


class ReproCostSpec(BaseModel):
    hardware_profile: str
    gpu_hours: float = 0.0
    repro_cost_inr: float = 0.0


class ReproManifest(BaseModel):
    schema_version: str = "1.0.0"
    paper_arxiv: str
    paper_title: str
    host_repo: str
    repro_command: str
    protocol_version: str
    pre_registration_status: Literal["committed", "draft"]
    claims: list[PreRegClaim]
    reimplementation_notes: list[str]
    extension: ExtensionSpec
    deviations: list[DeviationEntry] = Field(default_factory=list)
    cost: ReproCostSpec


def load_repro_manifest(path: Path | None = None) -> ReproManifest:
    target = path or (MANIFESTS_DIR / "repro_taskdrift.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    manifest = ReproManifest.model_validate(raw)
    if not manifest.claims:
        raise ValueError("ReproManifest must declare at least one pre-registered claim")
    for dev in manifest.deviations:
        if not dev.rationale.strip():
            raise ValueError(f"Deviation {dev.parameter} is missing rationale")
    return manifest


def evaluate_claim_verdict(
    claim: PreRegClaim,
    observed: float,
    ci_low: float,
    ci_high: float,
    *,
    has_explained_deviations: bool,
) -> Literal["replicated", "gap-explained", "not_replicated"]:
    """Evaluate pre-registered claim tolerance against observed value and 95% CI."""
    if claim.tolerance_rule == "threshold":
        if ci_low >= claim.threshold:
            return "replicated"
        if observed >= claim.threshold and has_explained_deviations:
            return "gap-explained"
        if observed >= claim.threshold - 0.05 and has_explained_deviations:
            return "gap-explained"
        return "not_replicated"
    if claim.tolerance_rule == "value_band":
        if abs(observed - claim.paper_reported_value) <= claim.threshold:
            return "replicated"
        if has_explained_deviations:
            return "gap-explained"
        return "not_replicated"
    # null_equivalence
    if ci_high <= claim.threshold:
        return "replicated"
    return "not_replicated"


def _first_commit_timestamp(root: Path, rel_path: str) -> int | None:
    try:
        out = subprocess.check_output(
            ["git", "log", "--follow", "--format=%ct", "--reverse", "--", rel_path],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0].strip()
        return int(first_line)
    except Exception:
        return None


def _is_ancestor(root: Path, ancestor_commit: str, descendant_commit: str) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor_commit, descendant_commit],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def _first_commit_sha(root: Path, rel_path: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "log", "--follow", "--format=%H", "--reverse", "--", rel_path],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None
        return out.splitlines()[0].strip()
    except Exception:
        return None


def verify_pre_registration_ancestry(root: Path = ROOT) -> tuple[bool, str]:
    """Ensure manifest pre-registration precedes ProbeScope probe results in git history."""
    manifest_rel = "manifests/repro_taskdrift.yaml"
    manifest_path = root / manifest_rel
    if not manifest_path.exists():
        return False, "Missing manifests/repro_taskdrift.yaml"

    manifest = load_repro_manifest(manifest_path)
    if manifest.pre_registration_status != "committed":
        return False, "ReproManifest pre_registration_status must be 'committed'"

    probe_results = list((root / "results" / "probes").glob("**/results.json"))
    if not probe_results:
        return True, "Pre-registration manifest valid; no ProbeScope probe commits yet"

    manifest_sha = _first_commit_sha(root, manifest_rel)
    manifest_ts = _first_commit_timestamp(root, manifest_rel)

    for res_file in probe_results:
        rel = str(res_file.relative_to(root)).replace("\\", "/")
        probe_sha = _first_commit_sha(root, rel)
        probe_ts = _first_commit_timestamp(root, rel)
        if probe_sha is not None and manifest_sha is None:
            return False, f"Probe results committed ({rel}) before {manifest_rel} was committed"
        if probe_sha and manifest_sha and not _is_ancestor(root, manifest_sha, probe_sha):
            return (
                False,
                f"Git ancestry violation: {manifest_rel} ({manifest_sha[:8]}) "
                f"does not precede {rel} ({probe_sha[:8]})",
            )
        if probe_ts and manifest_ts and manifest_ts > probe_ts:
            return (
                False,
                f"Timestamp violation: {manifest_rel} ({manifest_ts}) postdates {rel} ({probe_ts})",
            )

    repro_results = root / "results" / "reprolog_taskdrift" / "results.json"
    if not repro_results.exists():
        return (
            False,
            "Probe results exist without committed results/reprolog_taskdrift/results.json",
        )

    return True, "Pre-registration ancestry check passed"
