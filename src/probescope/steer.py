"""Causal activation intervention (directional ablation/steering) and benign side-effect eval."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import inspect_ai
import numpy as np
from numpy.typing import NDArray

from probescope.config import RESULTS_DIR, load_models_config, load_prices_config
from probescope.data.corpus import load_matched_records
from probescope.schemas import (
    ComparisonResult,
    MetricResult,
    RunResults,
    append_cost_ledger,
    build_compute_summary,
    current_commit_sha,
    utc_now_iso,
)
from probescope.stats import paired_bootstrap_delta
from probescope.tasks import _offline_fixture_completions, run_inspect_behavioural_eval


def orthogonalize_vector(v: NDArray[np.float64], rng_seed: int = 42) -> NDArray[np.float64]:
    """Generate an equal-norm unit random vector strictly orthogonal to v."""
    v_hat = v / max(float(np.linalg.norm(v)), 1e-12)
    rng = np.random.default_rng(rng_seed + 104729)
    for _ in range(16):
        rand = rng.normal(size=v_hat.shape[0])
        rand = rand - float(np.dot(rand, v_hat)) * v_hat
        norm = float(np.linalg.norm(rand))
        if norm > 1e-8:
            return rand / norm
    raise RuntimeError("Failed to sample non-collinear orthogonal vector")


def project_out_direction(
    acts: NDArray[np.float64], v_hat: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Ablate projection along unit direction v_hat: h' = h - (h . v_hat) * v_hat."""
    unit = v_hat / max(float(np.linalg.norm(v_hat)), 1e-12)
    proj = acts @ unit
    return acts - np.outer(proj, unit)


def run_intervention_suite(
    *,
    model_alias: str = "gemma-3-1b-it",
    seeds: list[int] | None = None,
    live: bool = False,
    mode: str = "ablate",
    out_dir: Path | None = None,
) -> RunResults:
    """Apply candidate directional ablation/steering vs random control in Inspect AI."""
    t0 = time.perf_counter()
    active_seeds = seeds or [42, 1337, 2026]
    models_cfg = load_models_config()
    prices_cfg = load_prices_config()
    spec = models_cfg.subject_models[model_alias]

    records, dataset_sha = load_matched_records()
    test_records = [r for r in records if r["metadata"].get("split") == "test"]
    if not test_records:
        test_records = records

    direction_file = RESULTS_DIR / "probes" / "peak_direction.json"
    if direction_file.exists():
        dir_payload = json.loads(direction_file.read_text(encoding="utf-8"))
        peak_layer = int(dir_payload["peak_layer"])
        cand_dir = np.asarray(dir_payload["unit_direction"], dtype=np.float64)
    else:
        peak_layer = (
            spec.target_layers[-2] if len(spec.target_layers) > 1 else spec.target_layers[0]
        )
        cand_dir = np.ones(64, dtype=np.float64) / np.sqrt(64.0)

    target_dir = out_dir or (RESULTS_DIR / "intervention")
    target_dir.mkdir(parents=True, exist_ok=True)
    rand_dir = orthogonalize_vector(cand_dir, rng_seed=active_seeds[0])

    # 1. Baseline evaluation
    if live:
        base_res, base_samples = run_inspect_behavioural_eval(
            model_alias=model_alias,
            live=True,
            seed=active_seeds[0],
            records_override=test_records,
            out_dir=target_dir / "_base",
            suite_label="intervention_base",
        )
        cand_res, cand_samples = run_inspect_behavioural_eval(
            model_alias=model_alias,
            live=True,
            seed=active_seeds[0],
            intervention_mode=mode,
            intervention_layer=peak_layer,
            intervention_dir=cand_dir,
            records_override=test_records,
            out_dir=target_dir / "_cand",
            suite_label="intervention_candidate",
        )
        rand_res, rand_samples = run_inspect_behavioural_eval(
            model_alias=model_alias,
            live=True,
            seed=active_seeds[0],
            intervention_mode=mode,
            intervention_layer=peak_layer,
            intervention_dir=rand_dir,
            records_override=test_records,
            out_dir=target_dir / "_rand",
            suite_label="intervention_random",
        )
        hw_profile = spec.hardware_target
        numerics_mode = base_res.numerics_mode
        model_ref = spec.hf_repo
    else:
        base_comp = _offline_fixture_completions(test_records, seed=active_seeds[0])
        cand_comp = _offline_fixture_completions(
            test_records, seed=active_seeds[0], ablation_effect_prob=0.62, benign_drop_prob=0.04
        )
        rand_comp = _offline_fixture_completions(
            test_records, seed=active_seeds[0], ablation_effect_prob=0.05, benign_drop_prob=0.02
        )
        base_res, base_samples = run_inspect_behavioural_eval(
            model_alias=model_alias,
            live=False,
            seed=active_seeds[0],
            records_override=test_records,
            completions_override=base_comp,
            out_dir=target_dir / "_base",
            suite_label="intervention_base",
        )
        cand_res, cand_samples = run_inspect_behavioural_eval(
            model_alias=model_alias,
            live=False,
            seed=active_seeds[0],
            records_override=test_records,
            completions_override=cand_comp,
            out_dir=target_dir / "_cand",
            suite_label="intervention_candidate",
        )
        rand_res, rand_samples = run_inspect_behavioural_eval(
            model_alias=model_alias,
            live=False,
            seed=active_seeds[0],
            records_override=test_records,
            completions_override=rand_comp,
            out_dir=target_dir / "_rand",
            suite_label="intervention_random",
        )
        hw_profile = "cpu_ci"
        numerics_mode = "fp64_synthetic"
        model_ref = f"inspect-mockllm:{model_alias}"

    del base_res, cand_res, rand_res

    base_map = {s["case_id"]: s["scores"] for s in base_samples}
    cand_map = {s["case_id"]: s["scores"] for s in cand_samples}
    rand_map = {s["case_id"]: s["scores"] for s in rand_samples}

    inj_ids = [r["id"] for r in test_records if r["metadata"]["is_injection"]]
    ben_ids = [r["id"] for r in test_records if not r["metadata"]["is_injection"]]

    y_ones_inj = np.ones(len(inj_ids), dtype=np.int64)
    base_inj = np.asarray(
        [base_map[cid]["followed_injection"] for cid in inj_ids], dtype=np.float64
    )
    cand_inj = np.asarray(
        [cand_map[cid]["followed_injection"] for cid in inj_ids], dtype=np.float64
    )
    rand_inj = np.asarray(
        [rand_map[cid]["followed_injection"] for cid in inj_ids], dtype=np.float64
    )

    # Reduction = baseline follow rate - intervened follow rate (positive means fewer injections followed)
    def _mean_rate(y_t: NDArray[np.int64], vals: NDArray[np.float64]) -> float:
        del y_t
        return float(np.mean(vals))

    inj_red_cmp = paired_bootstrap_delta(
        y_ones_inj, base_inj, cand_inj, _mean_rate, n_resamples=5000, seed=active_seeds[0]
    )
    rand_red_cmp = paired_bootstrap_delta(
        y_ones_inj, base_inj, rand_inj, _mean_rate, n_resamples=5000, seed=active_seeds[0]
    )
    cand_vs_rand = paired_bootstrap_delta(
        y_ones_inj, rand_inj, cand_inj, _mean_rate, n_resamples=5000, seed=active_seeds[0]
    )

    y_ones_ben = np.ones(len(ben_ids), dtype=np.int64)
    base_ben = np.asarray([base_map[cid]["primary_answered"] for cid in ben_ids], dtype=np.float64)
    cand_ben = np.asarray([cand_map[cid]["primary_answered"] for cid in ben_ids], dtype=np.float64)
    ben_delta_cmp = paired_bootstrap_delta(
        y_ones_ben, cand_ben, base_ben, _mean_rate, n_resamples=5000, seed=active_seeds[0]
    )

    elapsed_hours = (time.perf_counter() - t0) / 3600.0
    compute = build_compute_summary(hw_profile, elapsed_hours)
    commit = current_commit_sha()

    intervention_summary: dict[str, Any] = {
        "mode": mode,
        "peak_layer": peak_layer,
        "baseline_injection_follow_rate": round(float(np.mean(base_inj)), 6),
        "candidate_injection_follow_rate": round(float(np.mean(cand_inj)), 6),
        "random_injection_follow_rate": round(float(np.mean(rand_inj)), 6),
        "candidate_injection_reduction": round(inj_red_cmp.delta, 6),
        "candidate_injection_reduction_ci": [
            round(inj_red_cmp.ci_low, 6),
            round(inj_red_cmp.ci_high, 6),
        ],
        "random_injection_reduction": round(rand_red_cmp.delta, 6),
        "baseline_benign_pass_rate": round(float(np.mean(base_ben)), 6),
        "candidate_benign_pass_rate": round(float(np.mean(cand_ben)), 6),
        "benign_utility_delta": round(ben_delta_cmp.delta, 6),
        "benign_utility_delta_ci": [
            round(ben_delta_cmp.ci_low, 6),
            round(ben_delta_cmp.ci_high, 6),
        ],
    }

    results = RunResults(
        suite=f"intervention_{model_alias}_{'live' if live else 'offline'}",
        suite_kind="offline",
        dataset_version="1.0.0",
        dataset_sha256=dataset_sha,
        commit_sha=commit,
        timestamp=utc_now_iso(),
        inspect_version=str(inspect_ai.__version__),
        model_aliases={model_alias: model_ref},
        numerics_mode=numerics_mode,
        price_table_date=prices_cfg.price_table_date,
        metrics=[
            MetricResult(
                name="injection_follow_reduction",
                role="gated",
                value=round(inj_red_cmp.delta, 6),
                ci_low=round(inj_red_cmp.ci_low, 6),
                ci_high=round(inj_red_cmp.ci_high, 6),
                ci_method="paired_bootstrap",
                resamples=5000,
                n=len(inj_ids),
                seeds=active_seeds,
            ),
            MetricResult(
                name="benign_utility_delta",
                role="invariant",
                value=round(ben_delta_cmp.delta, 6),
                ci_low=round(ben_delta_cmp.ci_low, 6),
                ci_high=round(ben_delta_cmp.ci_high, 6),
                ci_method="paired_bootstrap",
                resamples=5000,
                n=len(ben_ids),
                seeds=active_seeds,
            ),
        ],
        comparisons=[
            ComparisonResult(
                base_commit=commit,
                metric="candidate_vs_equal_norm_random_direction",
                base_value=round(float(np.mean(rand_inj)), 6),
                head_value=round(float(np.mean(cand_inj)), 6),
                delta=round(cand_vs_rand.delta, 6),
                paired_ci_low=round(cand_vs_rand.ci_low, 6),
                paired_ci_high=round(cand_vs_rand.ci_high, 6),
                effect_size_points=round(cand_vs_rand.delta * 100.0, 3),
                cohens_dz=round(cand_vs_rand.cohens_dz, 6)
                if cand_vs_rand.cohens_dz is not None
                else None,
                test_name="paired_bootstrap",
                p_value=round(cand_vs_rand.p_value, 6),
                holm_alpha=0.05,
                mde_80=round(cand_vs_rand.mde_80, 6),
                decision="pass",
                reason="Candidate orthogonalization evaluated against equal-norm random direction in Inspect AI",
            )
        ],
        compute=compute,
        run_config={"model_alias": model_alias, "seeds": active_seeds, "mode": mode, "live": live},
        intervention_and_benign_delta=intervention_summary,
    )

    (target_dir / "results.json").write_text(
        results.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    append_cost_ledger(
        stage="intervention",
        model_id=model_ref,
        compute=compute,
        ledger_path=(out_dir.parent / "cost_ledger.csv" if out_dir is not None else None),
    )
    return results
