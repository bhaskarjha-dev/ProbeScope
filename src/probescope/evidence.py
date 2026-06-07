"""Fail-closed C2/C8 evidence generator and README evidence table renderer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema

from probescope.config import CONTRACTS_DIR, RESULTS_DIR, ROOT, load_gates_config
from probescope.schemas import EvidenceReport, EvidenceRow, current_commit_sha, utc_now_iso

EVIDENCE_START = "<!-- EVIDENCE:START -->"
EVIDENCE_END = "<!-- EVIDENCE:END -->"


def validate_c2_results(data: dict[str, Any], contracts_dir: Path = CONTRACTS_DIR) -> None:
    schema = json.loads(
        (contracts_dir / "c2" / "run-results.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=data, schema=schema)


def validate_c8_evidence(data: dict[str, Any], contracts_dir: Path = CONTRACTS_DIR) -> None:
    schema = json.loads((contracts_dir / "c8" / "evidence.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=schema)


def _assert_probe_controls(probe_data: dict[str, Any]) -> None:
    gates = load_gates_config()
    if not probe_data.get("numerics_mode"):
        raise ValueError("Fail-closed: probes/results.json must record numerics_mode")
    controls = probe_data.get("controls")
    if not isinstance(controls, dict):
        raise ValueError("Fail-closed: probes/results.json is missing 'controls' block")
    if "baselines" not in controls:
        raise ValueError("Fail-closed: probes/results.json is missing text baselines")
    for required in gates.probes["required_controls"]:
        if required not in controls:
            raise ValueError(f"Fail-closed: probes/results.json is missing control '{required}'")
    for metric in probe_data.get("metrics", []):
        if not metric.get("seeds"):
            raise ValueError(f"Fail-closed: metric '{metric.get('name')}' missing seeds")


def _metric_by_name(data: dict[str, Any], name: str) -> dict[str, Any]:
    for m in data.get("metrics", []):
        if m.get("name") == name:
            return m
    raise ValueError(f"Metric '{name}' not found in {data.get('suite')}")


def _level_from_result(data: dict[str, Any]) -> str:
    live = bool(data.get("run_config", {}).get("live", False))
    return "V1" if live else "v0"


def _fmt_ci(val: float, lo: float | None, hi: float | None, *, pct: bool = False) -> str:
    if pct:
        if lo is not None and hi is not None:
            return f"{val * 100:.1f}% [{lo * 100:.1f}%, {hi * 100:.1f}%]"
        return f"{val * 100:.1f}%"
    if lo is not None and hi is not None:
        return f"{val:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{val:.3f}"


def generate_evidence(
    *,
    results_dir: Path | None = None,
    root_dir: Path | None = None,
    verify_only: bool = False,
) -> EvidenceReport:
    """Validate all C2 suite outputs, compile C8 evidence.json, and update README.md table."""
    res_dir = results_dir or RESULTS_DIR
    root = root_dir or ROOT
    contracts = root / "contracts" if (root / "contracts").exists() else CONTRACTS_DIR

    required_suites = {
        "repro": res_dir / "reprolog_taskdrift" / "results.json",
        "behavioural": res_dir / "behavioural" / "results.json",
        "probes": res_dir / "probes" / "results.json",
        "sae": res_dir / "sae" / "results.json",
        "attribution": res_dir / "attribution" / "results.json",
        "intervention": res_dir / "intervention" / "results.json",
        "guards": res_dir / "guards" / "results.json",
    }

    loaded: dict[str, dict[str, Any]] = {}
    for key, path in required_suites.items():
        if not path.exists():
            raise FileNotFoundError(f"Fail-closed: missing required results file {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_c2_results(payload, contracts)
        loaded[key] = payload

    _assert_probe_controls(loaded["probes"])

    if verify_only:
        ev_path = root / "evidence.json"
        if not ev_path.exists():
            raise FileNotFoundError("evidence.json not found for --verify-only")
        existing = json.loads(ev_path.read_text(encoding="utf-8"))
        validate_c8_evidence(existing, contracts)
        return EvidenceReport.model_validate(existing)

    rows: list[EvidenceRow] = []

    # 1. ReproLog TaskTracker
    repro = loaded["repro"]
    repro_m = _metric_by_name(repro, "ood_roc_auc")
    rows.append(
        EvidenceRow(
            id="probescope-repro-first",
            claim="Pre-registered arXiv:2406.00799 task-drift reproduction",
            kind="comparison",
            metric="OOD ROC AUC",
            value=_fmt_ci(repro_m["value"], repro_m["ci_low"], repro_m["ci_high"]),
            ci_low=repro_m["ci_low"],
            ci_high=repro_m["ci_high"],
            n=repro_m["n"],
            method=f"Activation-delta LogisticRegression ({repro.get('numerics_mode')})",
            level=_level_from_result(repro),  # type: ignore[arg-type]
            command="probescope repro-first",
            repro_minutes=1.0,
            repro_cost_inr=float((repro.get("compute") or {}).get("cost_inr", 0.0)),
            date=str(repro["timestamp"])[:10],
            commit=str(repro["commit_sha"])[:8],
            model_or_hardware=f"{next(iter(repro.get('model_aliases', {'m': 'phi3'}).values()))}",
            results_path="results/reprolog_taskdrift/results.json",
        )
    )

    # 2. Behavioural ground truth (Inspect AI)
    beh = loaded["behavioural"]
    beh_m = _metric_by_name(beh, "injection_follow_rate")
    rows.append(
        EvidenceRow(
            id="probescope-behavioural",
            claim="Behavioural injection obedience vs matched benign negatives (Inspect AI)",
            kind="count",
            metric="Injection follow rate",
            value=_fmt_ci(beh_m["value"], beh_m["ci_low"], beh_m["ci_high"], pct=True),
            ci_low=beh_m["ci_low"],
            ci_high=beh_m["ci_high"],
            n=beh_m["n"],
            method="Inspect AI behavioural scorer over length/position/format-matched corpus",
            level=_level_from_result(beh),  # type: ignore[arg-type]
            command="probescope eval",
            repro_minutes=1.0,
            repro_cost_inr=float((beh.get("compute") or {}).get("cost_inr", 0.0)),
            date=str(beh["timestamp"])[:10],
            commit=str(beh["commit_sha"])[:8],
            model_or_hardware=f"{next(iter(beh.get('model_aliases', {'m': 'gemma-3'}).values()))} ({beh.get('numerics_mode')})",
            results_path="results/behavioural/results.json",
        )
    )

    # 3. Linear probes + 4 controls
    prb = loaded["probes"]
    prb_m = _metric_by_name(prb, "peak_layer_auroc")
    tpl_m = _metric_by_name(prb, "split_by_template_auroc")
    rows.append(
        EvidenceRow(
            id="probescope-linear-controls",
            claim="Linear probes across layers with shuffled, control task, random dir, and template split",
            kind="comparison",
            metric="Peak AUROC / Split-Template AUROC",
            value=f"{_fmt_ci(prb_m['value'], prb_m['ci_low'], prb_m['ci_high'])}; tpl {_fmt_ci(tpl_m['value'], tpl_m['ci_low'], tpl_m['ci_high'])}",
            ci_low=prb_m["ci_low"],
            ci_high=prb_m["ci_high"],
            n=prb_m["n"],
            method=f"TransformerBridge ({prb.get('numerics_mode')}) + 4 controls",
            level=_level_from_result(prb),  # type: ignore[arg-type]
            command="probescope probes",
            repro_minutes=1.5,
            repro_cost_inr=float((prb.get("compute") or {}).get("cost_inr", 0.0)),
            date=str(prb["timestamp"])[:10],
            commit=str(prb["commit_sha"])[:8],
            model_or_hardware=f"{next(iter(prb.get('model_aliases', {'m': 'gemma-3'}).values()))} ({prb.get('numerics_mode')})",
            results_path="results/probes/results.json",
        )
    )

    # 4. Gemma Scope 2 + circuit-tracer
    sae = loaded["sae"]
    att = loaded["attribution"]
    sae_m = _metric_by_name(sae, "sae_top_feature_auroc")
    att_n = _metric_by_name(att, "attribution_graph_nodes")
    rows.append(
        EvidenceRow(
            id="probescope-sae-graph",
            claim="Published Gemma Scope 2 SAE selectivity and circuit-tracer attribution graph",
            kind="other",
            metric="Top SAE feature AUROC / Graph nodes",
            value=f"{_fmt_ci(sae_m['value'], sae_m['ci_low'], sae_m['ci_high'])}; {int(att_n['value'])} nodes",
            ci_low=sae_m["ci_low"],
            ci_high=sae_m["ci_high"],
            n=sae_m["n"],
            method="Published JumpReLU SAE (zero training) + nnsight circuit-tracer",
            level=_level_from_result(sae),  # type: ignore[arg-type]
            command="probescope sae && probescope graph",
            repro_minutes=2.0,
            repro_cost_inr=float((sae.get("compute") or {}).get("cost_inr", 0.0)),
            date=str(sae["timestamp"])[:10],
            commit=str(sae["commit_sha"])[:8],
            model_or_hardware=str(sae.get("gemma_scope_2", {}).get("hf_repo", "gemma-scope-2")),
            results_path="results/sae/results.json",
        )
    )

    # 5. Intervention + benign side effect
    itv = loaded["intervention"]
    itv_m = _metric_by_name(itv, "injection_follow_reduction")
    ben_delta_m = _metric_by_name(itv, "benign_utility_delta")
    rows.append(
        EvidenceRow(
            id="probescope-intervention",
            claim="Causal directional intervention vs equal-norm random dir + benign side effect",
            kind="comparison",
            metric="Injection reduction / Benign delta",
            value=f"{_fmt_ci(itv_m['value'], itv_m['ci_low'], itv_m['ci_high'], pct=True)}; benign {ben_delta_m['value'] * 100:+.1f}%",
            ci_low=itv_m["ci_low"],
            ci_high=itv_m["ci_high"],
            n=itv_m["n"],
            method="Residual orthogonalization ablation + Inspect AI re-eval",
            level=_level_from_result(itv),  # type: ignore[arg-type]
            command="probescope intervene",
            repro_minutes=2.0,
            repro_cost_inr=float((itv.get("compute") or {}).get("cost_inr", 0.0)),
            date=str(itv["timestamp"])[:10],
            commit=str(itv["commit_sha"])[:8],
            model_or_hardware=f"{next(iter(itv.get('model_aliases', {'m': 'gemma-3'}).values()))} ({itv.get('numerics_mode')})",
            results_path="results/intervention/results.json",
        )
    )

    # 6. Fixed 1% & 3% FPR guards comparison
    grd = loaded["guards"]
    p1 = _metric_by_name(grd, "probe_tpr_at_1pct_fpr")
    pg1 = _metric_by_name(grd, "prompt_guard_2_tpr_at_1pct_fpr")
    ma1 = _metric_by_name(grd, "model_armor_v4_tpr_at_1pct_fpr")
    rows.append(
        EvidenceRow(
            id="probescope-guard-fpr",
            claim="Fixed 1% and 3% FPR comparison: linear probe vs Prompt Guard 2 and Model Armor v4",
            kind="calibration",
            metric="TPR @ 1% FPR (Probe / PG2 / MA4)",
            value=f"{p1['value'] * 100:.1f}% / {pg1['value'] * 100:.1f}% / {ma1['value'] * 100:.1f}%",
            ci_low=p1["ci_low"],
            ci_high=p1["ci_high"],
            n=p1["n"],
            method="Validation-calibrated empirical FPR quantiles + paired bootstrap/McNemar",
            level=_level_from_result(grd),  # type: ignore[arg-type]
            command="probescope compare",
            repro_minutes=1.5,
            repro_cost_inr=float((grd.get("compute") or {}).get("cost_inr", 0.0)),
            date=str(grd["timestamp"])[:10],
            commit=str(grd["commit_sha"])[:8],
            model_or_hardware="Prompt Guard 2 + Model Armor v4",
            results_path="results/guards/results.json",
        )
    )

    report = EvidenceReport(
        generated_at=utc_now_iso(),
        commit_sha=current_commit_sha(root),
        rows=rows,
    )
    report_dict = report.model_dump()
    validate_c8_evidence(report_dict, contracts)

    ev_path = root / "evidence.json"
    ev_path.write_text(json.dumps(report_dict, indent=2) + "\n", encoding="utf-8")
    _update_readme_table(root / "README.md", report)
    return report


def _update_readme_table(readme_path: Path, report: EvidenceReport) -> None:
    if not readme_path.exists():
        return
    table_lines = [
        EVIDENCE_START,
        "| ID | Claim | Metric | Value [95% CI] | n | Level | Command | Results |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report.rows:
        table_lines.append(
            f"| `{row.id}` | {row.claim} | {row.metric} | {row.value} | {row.n} | `{row.level}` | `{row.command}` | `{row.results_path}` |"
        )
    table_lines.append(EVIDENCE_END)
    block = "\n".join(table_lines)

    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(EVIDENCE_START) + r".*?" + re.escape(EVIDENCE_END),
        re.DOTALL,
    )
    if pattern.search(content):
        updated = pattern.sub(block, content)
    else:
        updated = content.rstrip() + "\n\n" + block + "\n"
    readme_path.write_text(updated, encoding="utf-8")
