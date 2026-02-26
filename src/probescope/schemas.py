"""Typed schemas aligned with embedded C2 and C8 JSON contracts."""

from __future__ import annotations

import csv
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from probescope.config import COST_DIR, ROOT, load_prices_config


class MetricResult(BaseModel):
    name: str
    role: Literal["gated", "warn", "invariant", "budget"] = "gated"
    value: float
    ci_low: float
    ci_high: float
    ci_method: str
    resamples: int = 10000
    n: int
    epochs: int = 1
    is_judged: bool = False
    seeds: list[int] = Field(default_factory=list)


class ComparisonResult(BaseModel):
    base_commit: str
    metric: str
    base_value: float
    head_value: float
    delta: float
    paired_ci_low: float
    paired_ci_high: float
    effect_size_points: float
    cohens_dz: float | None = None
    test_name: str
    p_value: float
    holm_alpha: float = 0.05
    mde_80: float = 0.0
    decision: Literal["pass", "block", "warn", "incomparable"] = "pass"
    reason: str = ""


class ComputeSummary(BaseModel):
    hardware_profile: str
    gpu_model: str
    gpu_hours: float
    rate_inr_per_hour: float
    rate_table_date: str
    cost_inr: float


class RunResults(BaseModel):
    schema_version: str = "1.0.0"
    suite: str
    suite_kind: Literal["offline", "online", "agent"] = "offline"
    dataset_version: str
    dataset_sha256: str
    commit_sha: str
    timestamp: str
    inspect_version: str
    holdout_version: str = "embedded-c2-1.0.0"
    model_aliases: dict[str, str] = Field(default_factory=dict)
    numerics_mode: str | None = None
    price_table_date: str | None = None
    metrics: list[MetricResult]
    comparisons: list[ComparisonResult] = Field(default_factory=list)
    compute: ComputeSummary | None = None
    environment: dict[str, Any] | None = None
    run_config: dict[str, Any] | None = None
    derived_from: list[dict[str, str]] | None = None
    controls: dict[str, Any] | None = None
    gemma_scope_2: dict[str, Any] | None = None
    circuit_tracer: dict[str, Any] | None = None
    intervention_and_benign_delta: dict[str, Any] | None = None
    fpr_1pct_3pct_comparison: dict[str, Any] | None = None


class EvidenceRow(BaseModel):
    id: str
    claim: str
    kind: Literal["comparison", "calibration", "power", "count", "latency", "cost", "other"]
    metric: str
    value: str
    ci_low: float | None = None
    ci_high: float | None = None
    n: int
    method: str
    level: Literal["V1", "V2", "V3", "v0"]
    command: str
    repro_minutes: float
    repro_cost_inr: float
    date: str
    commit: str
    model_or_hardware: str
    results_path: str


class EvidenceReport(BaseModel):
    schema_version: str = "1.0.0"
    project: str = "probescope"
    repository: str = "https://github.com/bhaskarjha-dev/probescope"
    generated_at: str
    commit_sha: str
    ci_run_url: str | None = None
    rows: list[EvidenceRow]


def current_commit_sha(root: Path = ROOT) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if sha:
            return sha
    except Exception:
        pass
    return "0000000000000000000000000000000000000000"


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_compute_summary(hardware_profile: str, gpu_hours: float) -> ComputeSummary:
    prices = load_prices_config()
    rate = prices.hardware.get(hardware_profile)
    if rate is None:
        raise ValueError(f"Unknown hardware profile in prices.yaml: {hardware_profile}")
    cost_inr = round(gpu_hours * rate.list_rate_inr_per_hour, 4)
    return ComputeSummary(
        hardware_profile=hardware_profile,
        gpu_model=rate.label,
        gpu_hours=round(gpu_hours, 6),
        rate_inr_per_hour=rate.list_rate_inr_per_hour,
        rate_table_date=prices.price_table_date,
        cost_inr=cost_inr,
    )


def append_cost_ledger(
    *,
    stage: str,
    model_id: str,
    compute: ComputeSummary,
    tokens_processed: int = 0,
    ledger_path: Path | None = None,
) -> None:
    target = ledger_path or (COST_DIR / "ledger.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "timestamp",
        "stage",
        "model_id",
        "hardware_profile",
        "gpu_hours",
        "rate_inr_per_hour",
        "cost_inr",
        "tokens_processed",
        "rate_table_date",
    ]
    write_header = not target.exists()
    with target.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(header)
        writer.writerow(
            [
                utc_now_iso(),
                stage,
                model_id,
                compute.hardware_profile,
                f"{compute.gpu_hours:.6f}",
                f"{compute.rate_inr_per_hour:.2f}",
                f"{compute.cost_inr:.4f}",
                str(tokens_processed),
                compute.rate_table_date,
            ]
        )
