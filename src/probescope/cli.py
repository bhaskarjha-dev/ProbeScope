"""ProbeScope CLI exposing data, check-hygiene, repro-first, eval, probes, sae, and evidence."""

from __future__ import annotations

import json
import sys

import typer
from rich.console import Console

from probescope.data.corpus import build_matched_corpus
from probescope.evidence import generate_evidence
from probescope.hygiene import audit_repo_hygiene
from probescope.probes import run_probe_suite
from probescope.repro.tasktracker import run_taskdrift_repro
from probescope.sae import run_sae_analysis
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
def evidence(
    verify_only: bool = typer.Option(
        False, "--verify-only", help="Only validate existing evidence.json"
    ),
) -> None:
    """Validate C2/C8 contracts, compile evidence.json, and update README.md."""
    rep = generate_evidence(verify_only=verify_only)
    console.print(f"[green]Evidence verified ({len(rep.rows)} rows).[/green]")


if __name__ == "__main__":
    sys.exit(app())
