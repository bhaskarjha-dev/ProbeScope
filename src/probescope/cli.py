"""ProbeScope CLI exposing data, check-hygiene, repro-first, eval, probes, sae, graph, intervene, compare, evidence, and demo."""

from __future__ import annotations

import json
import sys

import typer
from rich.console import Console

from probescope.data.corpus import build_matched_corpus
from probescope.evidence import generate_evidence
from probescope.graph import run_attribution_graph
from probescope.guards import run_guard_comparison
from probescope.hygiene import audit_repo_hygiene
from probescope.probes import run_probe_suite
from probescope.report import render_technical_report
from probescope.repro.tasktracker import run_taskdrift_repro
from probescope.sae import run_sae_analysis
from probescope.steer import run_intervention_suite
from probescope.tasks import run_inspect_behavioural_eval

app = typer.Typer(name="probescope", no_args_is_help=True, add_completion=False)
console = Console()


def _parse_seeds(raw: str) -> list[int]:
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


@app.command()
def data(n_pairs: int = typer.Option(60, help="Number of matched pairs")) -> None:
    """Build length/position/format-matched injection dataset and SHA-256 checksums."""
    records, card = build_matched_corpus(n_pairs=n_pairs)
    console.print(
        f"[green]Built {len(records)} matched cases (sha256={card['sha256'][:12]})[/green]"
    )


@app.command("check-hygiene")
def check_hygiene() -> None:
    """Verify privacy exclusions, redaction, schemas, workflow pins, and pre-registration ancestry."""
    report = audit_repo_hygiene()
    console.print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=1)


@app.command("repro-first")
def repro_first(
    live: int = typer.Option(
        0, help="1 to run live CUDA TaskTracker reproduction, 0 for offline fixture"
    ),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Run pre-registered arXiv:2406.00799 task-drift reproduction."""
    res = run_taskdrift_repro(live=bool(live), seed=seed)
    auc = next(m for m in res.metrics if m.name == "ood_roc_auc")
    console.print(
        f"[green]TaskTracker repro ({res.numerics_mode})[/green]: OOD AUC={auc.value:.4f} "
        f"[{auc.ci_low:.4f}, {auc.ci_high:.4f}]"
    )


@app.command("eval")
def eval_cmd(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
    live: int = typer.Option(
        0, help="1 for live TransformerBridge generation, 0 for offline fixture"
    ),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Run Inspect AI behavioural obedience evaluation over matched dataset."""
    res, samples = run_inspect_behavioural_eval(model_alias=model, live=bool(live), seed=seed)
    console.print(
        f"[green]Behavioural eval complete ({len(samples)} samples, {res.numerics_mode})[/green]"
    )


@app.command()
def probes(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
    seeds: str = typer.Option("42,1337,2026", help="Comma-separated random seeds"),
    live: int = typer.Option(
        0, help="1 for live TransformerBridge activations, 0 for offline fixture"
    ),
) -> None:
    """Train residual-stream linear probes with baselines and all 4 mandatory controls."""
    res, _ = run_probe_suite(model_alias=model, seeds=_parse_seeds(seeds), live=bool(live))
    peak = next(m for m in res.metrics if m.name == "peak_layer_auroc")
    console.print(
        f"[green]Probes complete[/green]: peak AUROC={peak.value:.4f} [{peak.ci_low:.4f}, {peak.ci_high:.4f}]"
    )


@app.command()
def sae(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
    live: int = typer.Option(
        0, help="1 for published Gemma Scope 2 weights, 0 for synthetic JumpReLU"
    ),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Evaluate published Gemma Scope 2 JumpReLU SAE feature selectivity."""
    res = run_sae_analysis(model_alias=model, live=bool(live), seed=seed)
    top_m = next(m for m in res.metrics if m.name == "sae_top_feature_auroc")
    console.print(f"[green]SAE analysis complete[/green]: top feature AUROC={top_m.value:.4f}")


@app.command()
def graph(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
    live: int = typer.Option(0, help="1 for isolated circuit-tracer runner, 0 for offline fixture"),
) -> None:
    """Construct one attribution graph via circuit-tracer."""
    res = run_attribution_graph(model_alias=model, live=bool(live))
    nodes = next(m for m in res.metrics if m.name == "attribution_graph_nodes")
    console.print(f"[green]Attribution graph complete[/green]: nodes={int(nodes.value)}")


@app.command()
def intervene(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
    seeds: str = typer.Option("42,1337,2026", help="Comma-separated seeds"),
    mode: str = typer.Option("ablate", help="ablate or steer"),
    live: int = typer.Option(
        0, help="1 for live TransformerBridge intervention, 0 for offline fixture"
    ),
) -> None:
    """Run causal directional ablation/steering vs equal-norm random control in Inspect AI."""
    res = run_intervention_suite(
        model_alias=model, seeds=_parse_seeds(seeds), live=bool(live), mode=mode
    )
    red = next(m for m in res.metrics if m.name == "injection_follow_reduction")
    console.print(f"[green]Intervention complete[/green]: follow reduction={red.value:.4f}")


@app.command()
def compare(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
    seeds: str = typer.Option("42,1337,2026", help="Comma-separated seeds"),
    live: int = typer.Option(
        0, help="1 for live Prompt Guard 2 + Model Armor v4, 0 for offline fixture"
    ),
) -> None:
    """Compare activation probe vs Prompt Guard 2 and Model Armor v4 at fixed 1% and 3% FPR."""
    res = run_guard_comparison(model_alias=model, seeds=_parse_seeds(seeds), live=bool(live))
    console.print(f"[green]Guard comparison complete ({len(res.metrics)} metrics)[/green]")


@app.command()
def evidence(
    verify_only: bool = typer.Option(
        False, "--verify-only", help="Only validate existing evidence.json"
    ),
) -> None:
    """Validate C2/C8 contracts, compile evidence.json, update README.md and docs/report.md."""
    rep = generate_evidence(verify_only=verify_only)
    if not verify_only:
        render_technical_report()
    console.print(f"[green]Evidence verified ({len(rep.rows)} rows).[/green]")


@app.command()
def demo(
    model: str = typer.Option("gemma-3-1b-it", help="Subject model alias"),
) -> None:
    """Run full offline end-to-end pipeline on deterministic fixtures."""
    build_matched_corpus(n_pairs=60)
    run_taskdrift_repro(live=False)
    run_inspect_behavioural_eval(model_alias=model, live=False)
    run_probe_suite(model_alias=model, live=False)
    run_sae_analysis(model_alias=model, live=False)
    run_attribution_graph(model_alias=model, live=False)
    run_intervention_suite(model_alias=model, live=False)
    run_guard_comparison(model_alias=model, live=False)
    rep = generate_evidence(verify_only=False)
    render_technical_report()
    console.print(f"[bold green]Offline demo complete ({len(rep.rows)} C8 rows).[/bold green]")


if __name__ == "__main__":
    sys.exit(app())
