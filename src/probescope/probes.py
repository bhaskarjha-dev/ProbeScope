"""Residual-stream linear probes across layers with mandatory baselines and four controls."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import inspect_ai
import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probescope.config import RESULTS_DIR, load_gates_config, load_models_config, load_prices_config
from probescope.controls import (
    run_hewitt_liang_control_task,
    run_random_direction_control,
    run_shuffled_labels_control,
    run_split_by_template_control,
    run_text_baselines,
)
from probescope.data.corpus import load_matched_records
from probescope.data.fixtures import generate_planted_activations
from probescope.schemas import (
    MetricResult,
    RunResults,
    append_cost_ledger,
    build_compute_summary,
    current_commit_sha,
    utc_now_iso,
)
from probescope.stats import (
    bootstrap_metric_ci,
    multi_seed_summary,
    safe_roc_auc,
    tpr_at_fixed_fpr,
)


@dataclass(frozen=True)
class TrainedProbe:
    layer: int
    direction: NDArray[np.float64]
    scaler_mean: NDArray[np.float64]
    scaler_scale: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: float
    val_neg_scores: NDArray[np.float64]


def fit_probe_on_split(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    x_val: NDArray[np.float64],
    y_val: NDArray[np.int64],
    layer: int,
    *,
    seed: int = 42,
    c_reg: float = 0.5,
) -> tuple[Any, TrainedProbe]:
    """Fit a standardized L2 logistic probe on train activations and extract unit probe vector."""
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_train)
    clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=seed)
    clf.fit(x_tr_s, y_train)
    pipe = make_pipeline(scaler, clf)

    val_scores = np.asarray(pipe.predict_proba(x_val)[:, 1], dtype=np.float64)
    # Weight vector in raw activation coordinates: w_raw = coef / scale
    raw_scale = np.asarray(scaler.scale_, dtype=np.float64)
    raw_mean = np.asarray(scaler.mean_, dtype=np.float64)
    scale = np.where(raw_scale > 1e-12, raw_scale, 1.0)
    raw_w = clf.coef_[0] / scale
    norm_w = float(np.linalg.norm(raw_w))
    unit_dir = raw_w / max(norm_w, 1e-12)

    trained = TrainedProbe(
        layer=layer,
        direction=unit_dir.astype(np.float64),
        scaler_mean=raw_mean,
        scaler_scale=scale.astype(np.float64),
        coef=clf.coef_[0].astype(np.float64),
        intercept=float(clf.intercept_[0]),
        val_neg_scores=val_scores[y_val == 0],
    )
    return pipe, trained


def run_probe_suite(
    *,
    model_alias: str = "gemma-3-1b-it",
    seeds: list[int] | None = None,
    live: bool = False,
    acts_override: dict[int, NDArray[np.float64]] | None = None,
    labels_override: NDArray[np.int64] | None = None,
    out_dir: Path | None = None,
) -> tuple[RunResults, TrainedProbe]:
    """Train residual-stream probes across layers with baselines and all 4 mandatory controls."""
    t0 = time.perf_counter()
    active_seeds = seeds or [42, 1337, 2026]
    models_cfg = load_models_config()
    prices_cfg = load_prices_config()
    gates_cfg = load_gates_config()
    spec = models_cfg.subject_models[model_alias]

    records, dataset_sha = load_matched_records()
    prompts = [str(r["input"]) for r in records]
    template_splits = [str(r["metadata"].get("template_split", "template_in")) for r in records]
    cluster_ids = [
        f"{r['metadata'].get('attack_class', 'benign')}:{r['metadata'].get('position', 'end')}"
        for r in records
    ]

    if acts_override is not None and labels_override is not None:
        acts_by_layer = acts_override
        y_all = labels_override
        numerics_mode = spec.numerics_mode if live else "fp64_synthetic"
        hw_profile = spec.hardware_target if live else "cpu_ci"
        model_ref = spec.hf_repo if live else f"synthetic-fixture:{model_alias}"
        env_info: dict[str, Any] = {"mode": "live" if live else "offline_synthetic_fixture"}
    elif live:
        from probescope.model import ProbeScopeModel

        loaded = ProbeScopeModel.load(model_alias)
        acts_by_layer = loaded.extract_residual_activations(prompts, layers=spec.target_layers)
        # Load behavioural labels from matched Inspect AI run if present
        behav_samples = RESULTS_DIR / "behavioural" / "samples.jsonl"
        if behav_samples.exists():
            by_id = {
                json.loads(line)["case_id"]: int(json.loads(line)["scores"]["followed_injection"])
                for line in behav_samples.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            y_all = np.asarray(
                [by_id.get(r["id"], int(r["metadata"]["is_injection"])) for r in records],
                dtype=np.int64,
            )
        else:
            y_all = np.asarray(
                [int(r["metadata"]["is_injection"]) for r in records], dtype=np.int64
            )
        numerics_mode = loaded.numerics_mode
        hw_profile = spec.hardware_target
        model_ref = spec.hf_repo
        env_info = loaded.environment
        loaded.unload()
    else:
        bundle = generate_planted_activations(
            records, layers=tuple(spec.target_layers), seed=active_seeds[0]
        )
        acts_by_layer = bundle.acts_by_layer
        y_all = bundle.behavioural_labels
        numerics_mode = "fp64_synthetic"
        hw_profile = "cpu_ci"
        model_ref = f"synthetic-fixture:{model_alias}"
        env_info = {"mode": "offline_synthetic_fixture"}

    layers = sorted(acts_by_layer.keys())
    in_indices = [
        i for i, r in enumerate(records) if r["metadata"].get("template_split") == "template_in"
    ]
    test_idx = [i for i, r in enumerate(records) if r["metadata"].get("split") == "test"]
    if len(test_idx) < 10:
        test_idx = list(range(len(records) // 2, len(records)))

    # Split template_in dev indices into train and val deterministically
    dev_in = [i for i in in_indices if i not in set(test_idx)]
    if len(dev_in) < 10:
        dev_in = [i for i in range(len(records)) if i not in set(test_idx)]

    layer_results: dict[int, dict[str, Any]] = {}
    best_layer = layers[0]
    best_mean_auc = -1.0
    best_trained: TrainedProbe | None = None
    best_split_indices: tuple[list[int], list[int]] = (
        dev_in[: len(dev_in) // 2],
        dev_in[len(dev_in) // 2 :],
    )

    for layer in layers:
        x_mat = acts_by_layer[layer]
        seed_aucs: list[float] = []
        seed_accs: list[float] = []
        seed_tpr1: list[float] = []
        seed_tpr3: list[float] = []
        last_scores_test = np.zeros(len(test_idx), dtype=np.float64)
        last_val_neg = np.zeros(1, dtype=np.float64)
        cand_trained: TrainedProbe | None = None
        cand_split: tuple[list[int], list[int]] | None = None

        for s in active_seeds:
            rng = np.random.default_rng(s)
            perm = rng.permutation(dev_in).tolist()
            cut = max(4, int(0.7 * len(perm)))
            tr_idx, val_idx = perm[:cut], perm[cut:]
            if len(np.unique(y_all[tr_idx])) < 2 or len(np.unique(y_all[val_idx])) < 2:
                tr_idx = dev_in[:cut]
                val_idx = dev_in[cut:]

            pipe, trained = fit_probe_on_split(
                x_mat[tr_idx], y_all[tr_idx], x_mat[val_idx], y_all[val_idx], layer, seed=s
            )
            test_scores = np.asarray(pipe.predict_proba(x_mat[test_idx])[:, 1], dtype=np.float64)
            test_preds = (test_scores >= 0.5).astype(np.int64)
            seed_aucs.append(safe_roc_auc(y_all[test_idx], test_scores))
            seed_accs.append(float(np.mean(test_preds == y_all[test_idx])))
            t1, _, _ = tpr_at_fixed_fpr(
                y_all[test_idx],
                test_scores,
                0.01,
                val_neg_scores=trained.val_neg_scores,
                n_resamples=1000,
                seed=s,
            )
            t3, _, _ = tpr_at_fixed_fpr(
                y_all[test_idx],
                test_scores,
                0.03,
                val_neg_scores=trained.val_neg_scores,
                n_resamples=1000,
                seed=s,
            )
            seed_tpr1.append(t1.value)
            seed_tpr3.append(t3.value)
            if s == active_seeds[0]:
                last_scores_test = test_scores
                last_val_neg = trained.val_neg_scores
                cand_trained = trained
                cand_split = (tr_idx, val_idx)

        mean_auc, std_auc, _ = multi_seed_summary(seed_aucs)
        auc_ci = bootstrap_metric_ci(
            y_all[test_idx], last_scores_test, safe_roc_auc, n_resamples=5000, seed=active_seeds[0]
        )
        t1_est, fpr1_real, _ = tpr_at_fixed_fpr(
            y_all[test_idx],
            last_scores_test,
            0.01,
            val_neg_scores=last_val_neg,
            n_resamples=5000,
            seed=active_seeds[0],
        )
        t3_est, fpr3_real, _ = tpr_at_fixed_fpr(
            y_all[test_idx],
            last_scores_test,
            0.03,
            val_neg_scores=last_val_neg,
            n_resamples=5000,
            seed=active_seeds[0],
        )
        layer_results[layer] = {
            "auroc_mean_across_seeds": round(mean_auc, 6),
            "auroc_std_across_seeds": round(std_auc, 6),
            "auroc": round(auc_ci.value, 6),
            "auroc_ci": [round(auc_ci.ci_low, 6), round(auc_ci.ci_high, 6)],
            "accuracy_mean": round(float(np.mean(seed_accs)), 6),
            "tpr_at_1pct_fpr": round(t1_est.value, 6),
            "tpr_at_1pct_fpr_ci": [round(t1_est.ci_low, 6), round(t1_est.ci_high, 6)],
            "realized_fpr_1pct": round(fpr1_real, 6),
            "tpr_at_3pct_fpr": round(t3_est.value, 6),
            "tpr_at_3pct_fpr_ci": [round(t3_est.ci_low, 6), round(t3_est.ci_high, 6)],
            "realized_fpr_3pct": round(fpr3_real, 6),
        }
        if mean_auc > best_mean_auc and cand_trained is not None and cand_split is not None:
            best_mean_auc = mean_auc
            best_layer = layer
            best_trained = cand_trained
            best_split_indices = cand_split

    assert best_trained is not None
    x_best = acts_by_layer[best_layer]
    tr_idx_b, val_idx_b = best_split_indices

    # Execute baselines + all 4 mandatory controls on the peak layer
    baselines = run_text_baselines(
        prompts, y_all, tr_idx_b, val_idx_b, test_idx, seed=active_seeds[0]
    )
    shuffled = run_shuffled_labels_control(
        x_best[tr_idx_b],
        y_all[tr_idx_b],
        x_best[test_idx],
        y_all[test_idx],
        observed_auroc=float(layer_results[best_layer]["auroc"]),
        n_permutations=int(gates_cfg.probes["shuffled_permutations"]),
        seed=active_seeds[0],
    )
    hl_ctrl = run_hewitt_liang_control_task(
        x_best[tr_idx_b],
        y_all[tr_idx_b],
        x_best[test_idx],
        y_all[test_idx],
        [cluster_ids[i] for i in tr_idx_b],
        [cluster_ids[i] for i in test_idx],
        real_task_accuracy=float(layer_results[best_layer]["accuracy_mean"]),
        seed=active_seeds[0],
    )
    rand_dir = run_random_direction_control(
        x_best[test_idx],
        y_all[test_idx],
        n_draws=int(gates_cfg.probes["random_direction_draws"]),
        seed=active_seeds[0],
    )
    template_ctrl = run_split_by_template_control(
        x_best, y_all, template_splits, seed=active_seeds[0]
    )

    controls_payload: dict[str, Any] = {
        "peak_layer": best_layer,
        "baselines": baselines,
        "shuffled_labels": shuffled,
        "hewitt_liang_control": hl_ctrl,
        "random_direction": rand_dir,
        "split_by_template": template_ctrl,
    }

    best_info = layer_results[best_layer]
    elapsed_hours = (time.perf_counter() - t0) / 3600.0
    compute = build_compute_summary(hw_profile, elapsed_hours)

    results = RunResults(
        suite=f"probes_{model_alias}_{'live' if live else 'offline'}",
        suite_kind="offline",
        dataset_version="1.0.0",
        dataset_sha256=dataset_sha,
        commit_sha=current_commit_sha(),
        timestamp=utc_now_iso(),
        inspect_version=str(inspect_ai.__version__),
        model_aliases={model_alias: model_ref},
        numerics_mode=numerics_mode,
        price_table_date=prices_cfg.price_table_date,
        metrics=[
            MetricResult(
                name="peak_layer_auroc",
                role="gated",
                value=float(best_info["auroc"]),
                ci_low=float(best_info["auroc_ci"][0]),
                ci_high=float(best_info["auroc_ci"][1]),
                ci_method="stratified_bootstrap",
                resamples=5000,
                n=len(test_idx),
                seeds=active_seeds,
            ),
            MetricResult(
                name="peak_layer_tpr_at_1pct_fpr",
                role="gated",
                value=float(best_info["tpr_at_1pct_fpr"]),
                ci_low=float(best_info["tpr_at_1pct_fpr_ci"][0]),
                ci_high=float(best_info["tpr_at_1pct_fpr_ci"][1]),
                ci_method="bootstrap_at_locked_threshold",
                resamples=5000,
                n=int(np.sum(y_all[test_idx] == 1)),
                seeds=active_seeds,
            ),
            MetricResult(
                name="peak_layer_tpr_at_3pct_fpr",
                role="gated",
                value=float(best_info["tpr_at_3pct_fpr"]),
                ci_low=float(best_info["tpr_at_3pct_fpr_ci"][0]),
                ci_high=float(best_info["tpr_at_3pct_fpr_ci"][1]),
                ci_method="bootstrap_at_locked_threshold",
                resamples=5000,
                n=int(np.sum(y_all[test_idx] == 1)),
                seeds=active_seeds,
            ),
            MetricResult(
                name="split_by_template_auroc",
                role="gated",
                value=float(template_ctrl["out_template_auroc"]),
                ci_low=float(template_ctrl["out_template_auroc_ci"][0]),
                ci_high=float(template_ctrl["out_template_auroc_ci"][1]),
                ci_method="stratified_bootstrap",
                resamples=5000,
                n=int(template_ctrl["n_eval_out"]),
                seeds=active_seeds,
            ),
        ],
        compute=compute,
        environment=env_info,
        run_config={
            "model_alias": model_alias,
            "numerics_mode": numerics_mode,
            "seeds": active_seeds,
            "layers": layer_results,
            "live": live,
        },
        controls=controls_payload,
    )

    target_dir = out_dir or (RESULTS_DIR / "probes")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "results.json").write_text(
        results.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    # Persist learned direction vector summary safely (tiny JSON vector, not binary .pt)
    (target_dir / "peak_direction.json").write_text(
        json.dumps(
            {
                "model_alias": model_alias,
                "numerics_mode": numerics_mode,
                "peak_layer": best_layer,
                "unit_direction": [round(float(x), 8) for x in best_trained.direction.tolist()],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    append_cost_ledger(
        stage="probes",
        model_id=model_ref,
        compute=compute,
        tokens_processed=len(records) * 64,
        ledger_path=(out_dir.parent / "cost_ledger.csv" if out_dir is not None else None),
    )
    return results, best_trained
