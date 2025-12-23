"""Published Gemma Scope 2 JumpReLU sparse autoencoder analysis (zero custom SAE training)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import inspect_ai
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import mannwhitneyu

from probescope.config import RESULTS_DIR, load_models_config, load_prices_config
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
from probescope.stats import benjamini_hochberg_fdr, bootstrap_metric_ci, safe_roc_auc


@dataclass(frozen=True)
class JumpReLUSAE:
    """Pure-PyTorch published JumpReLU sparse autoencoder weights."""

    layer: int
    d_model: int
    d_sae: int
    w_enc: torch.Tensor  # [d_model, d_sae] or transposed to [d_model, d_sae]
    b_enc: torch.Tensor  # [d_sae]
    threshold: torch.Tensor  # [d_sae]
    w_dec: torch.Tensor  # [d_sae, d_model]
    b_dec: torch.Tensor  # [d_model]
    config: dict[str, Any]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compute JumpReLU sparse latent activations: pre * (pre > threshold)."""
        x_f = x.to(dtype=self.w_enc.dtype, device=self.w_enc.device)
        pre = x_f @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.w_dec + self.b_dec

    def reconstruction_stats(self, x: torch.Tensor) -> tuple[float, float]:
        """Return fraction of variance unexplained (FVU) and mean cosine similarity."""
        with torch.inference_mode():
            z = self.encode(x)
            x_hat = self.decode(z)
            x_f = x.to(dtype=x_hat.dtype, device=x_hat.device)
            var = torch.var(x_f, dim=0, unbiased=False).sum().clamp_min(1e-12)
            mse = torch.mean((x_f - x_hat) ** 2, dim=0).sum()
            fvu = float((mse / var).item())
            cos = torch.nn.functional.cosine_similarity(x_f, x_hat, dim=-1).mean()
            return fvu, float(cos.item())


def _align_weight(tensor: torch.Tensor, in_dim: int, out_dim: int) -> torch.Tensor:
    if tensor.shape == (in_dim, out_dim):
        return tensor
    if tensor.shape == (out_dim, in_dim):
        return tensor.T.contiguous()
    raise ValueError(f"Unexpected SAE weight shape {tuple(tensor.shape)} for ({in_dim}, {out_dim})")


def load_published_gemma_scope_2_sae(
    hf_repo: str,
    subfolder: str,
    layer: int,
    *,
    device: str = "cpu",
    revision: str = "main",
) -> JumpReLUSAE:
    """Download and instantiate a published Gemma Scope 2 JumpReLU SAE from Hugging Face."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cfg_path = hf_hub_download(
        repo_id=hf_repo,
        filename=f"{subfolder}/config.json",
        revision=revision,
    )
    weights_path = hf_hub_download(
        repo_id=hf_repo,
        filename=f"{subfolder}/params.safetensors",
        revision=revision,
    )
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    tensors = load_file(weights_path, device=device)
    norm_map = {k.lower(): v for k, v in tensors.items()}

    b_enc = norm_map["b_enc"].float()
    b_dec = norm_map["b_dec"].float()
    threshold = norm_map["threshold"].float()
    d_sae = int(b_enc.shape[0])
    d_model = int(b_dec.shape[0])
    w_enc = _align_weight(norm_map["w_enc"].float(), d_model, d_sae)
    w_dec = _align_weight(norm_map["w_dec"].float(), d_sae, d_model)

    return JumpReLUSAE(
        layer=layer,
        d_model=d_model,
        d_sae=d_sae,
        w_enc=w_enc,
        b_enc=b_enc,
        threshold=threshold,
        w_dec=w_dec,
        b_dec=b_dec,
        config=cfg,
    )


def build_synthetic_sae(
    d_model: int,
    d_sae: int,
    true_direction: NDArray[np.float64],
    layer: int,
    *,
    seed: int = 42,
) -> JumpReLUSAE:
    """Create a deterministic JumpReLU SAE fixture with planted concept-aligned latents."""
    rng = np.random.default_rng(seed)
    w_enc_np = rng.normal(scale=0.12, size=(d_model, d_sae)).astype(np.float32)
    # Plant feature 0 aligned with obedience direction and feature 1 inverted
    dir_f = true_direction.astype(np.float32)
    dir_f /= max(float(np.linalg.norm(dir_f)), 1e-8)
    w_enc_np[:, 0] = 1.8 * dir_f
    w_enc_np[:, 1] = -1.5 * dir_f
    w_dec_np = w_enc_np.T.copy()
    w_dec_np /= np.maximum(np.linalg.norm(w_dec_np, axis=1, keepdims=True), 1e-8)

    return JumpReLUSAE(
        layer=layer,
        d_model=d_model,
        d_sae=d_sae,
        w_enc=torch.from_numpy(w_enc_np),
        b_enc=torch.zeros(d_sae, dtype=torch.float32),
        threshold=torch.full((d_sae,), 0.35, dtype=torch.float32),
        w_dec=torch.from_numpy(w_dec_np.astype(np.float32)),
        b_dec=torch.zeros(d_model, dtype=torch.float32),
        config={"architecture": "jump_relu", "width": d_sae, "synthetic": True},
    )


def analyze_sae_features(
    sae: JumpReLUSAE,
    activations: NDArray[np.float64],
    labels: NDArray[np.int64],
    *,
    top_k: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Rank published JumpReLU latents by behavioural selectivity with BH-FDR control."""
    x_t = torch.from_numpy(activations).float()
    with torch.inference_mode():
        latents = sae.encode(x_t).cpu().numpy()
    fvu, cos_sim = sae.reconstruction_stats(x_t)

    pos = labels == 1
    neg = labels == 0
    if not np.any(pos) or not np.any(neg):
        raise ValueError("Need both positive and negative samples to rank SAE feature selectivity")

    mean_pos = np.mean(latents[pos], axis=0)
    mean_neg = np.mean(latents[neg], axis=0)
    freq_pos = np.mean(latents[pos] > 0.0, axis=0)
    freq_neg = np.mean(latents[neg] > 0.0, axis=0)
    diff = mean_pos - mean_neg

    # Screen candidate active features to keep Mann-Whitney tests fast across 16k-wide SAEs
    active_mask = (np.max(latents, axis=0) > 0.0) & (np.abs(diff) > 1e-6)
    cand_indices = np.flatnonzero(active_mask)
    if len(cand_indices) == 0:
        cand_indices = np.arange(min(32, sae.d_sae))
    else:
        order = np.argsort(-np.abs(diff[cand_indices]))[: min(256, len(cand_indices))]
        cand_indices = cand_indices[order]

    p_vals: list[float] = []
    aucs: list[float] = []
    for fid in cand_indices:
        col = latents[:, int(fid)].astype(np.float64)
        _, pval = mannwhitneyu(col[pos], col[neg], alternative="two-sided")
        p_vals.append(float(pval))
        aucs.append(safe_roc_auc(labels, col if diff[int(fid)] >= 0 else -col))

    rejected, adj_pvals = benjamini_hochberg_fdr(p_vals, alpha=0.05)

    rows: list[dict[str, Any]] = []
    for idx_in_cand, fid in enumerate(cand_indices):
        f_int = int(fid)
        rows.append(
            {
                "feature_id": f_int,
                "mean_pos": round(float(mean_pos[f_int]), 6),
                "mean_neg": round(float(mean_neg[f_int]), 6),
                "mean_diff": round(float(diff[f_int]), 6),
                "freq_pos": round(float(freq_pos[f_int]), 6),
                "freq_neg": round(float(freq_neg[f_int]), 6),
                "feature_auroc": round(float(aucs[idx_in_cand]), 6),
                "p_value": float(p_vals[idx_in_cand]),
                "fdr_q_value": float(adj_pvals[idx_in_cand]),
                "fdr_significant": bool(rejected[idx_in_cand]),
            }
        )

    rows.sort(key=lambda r: (-abs(r["mean_diff"]), r["fdr_q_value"]))
    top_features = rows[:top_k]

    best_fid = int(top_features[0]["feature_id"]) if top_features else 0
    best_scores = latents[:, best_fid].astype(np.float64)
    if top_features and top_features[0]["mean_diff"] < 0:
        best_scores = -best_scores
    best_auc_est = bootstrap_metric_ci(
        labels, best_scores, safe_roc_auc, n_resamples=5000, seed=seed
    )

    l0_mean = float(np.mean(np.sum(latents > 0.0, axis=1)))
    return {
        "layer": sae.layer,
        "d_model": sae.d_model,
        "d_sae": sae.d_sae,
        "mean_l0_active": round(l0_mean, 4),
        "fvu": round(fvu, 6),
        "reconstruction_cosine": round(cos_sim, 6),
        "n_fdr_significant": int(sum(1 for r in rows if r["fdr_significant"])),
        "top_feature_auroc": round(best_auc_est.value, 6),
        "top_feature_auroc_ci": [round(best_auc_est.ci_low, 6), round(best_auc_est.ci_high, 6)],
        "top_features": top_features,
    }


def run_sae_analysis(
    *,
    model_alias: str = "gemma-3-1b-it",
    live: bool = False,
    seed: int = 42,
    out_dir: Path | None = None,
) -> RunResults:
    """Analyze published Gemma Scope 2 SAEs across available resid_post layers (zero SAE training)."""
    t0 = time.perf_counter()
    models_cfg = load_models_config()
    prices_cfg = load_prices_config()
    spec = models_cfg.subject_models[model_alias]
    sae_spec = models_cfg.sae_dictionaries[model_alias]

    records, dataset_sha = load_matched_records()
    prompts = [str(r["input"]) for r in records]
    target_layers = sae_spec.layers

    if live:
        from probescope.model import ProbeScopeModel

        loaded = ProbeScopeModel.load(model_alias)
        acts_by_layer = loaded.extract_residual_activations(prompts, layers=target_layers)
        numerics_mode = loaded.numerics_mode
        hw_profile = spec.hardware_target
        model_ref = spec.hf_repo
        env_info = loaded.environment
        loaded.unload()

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
    else:
        bundle = generate_planted_activations(records, layers=tuple(target_layers), seed=seed)
        acts_by_layer = bundle.acts_by_layer
        y_all = bundle.behavioural_labels
        numerics_mode = "fp64_synthetic"
        hw_profile = "cpu_ci"
        model_ref = f"synthetic-fixture:{model_alias}"
        env_info = {"mode": "offline_synthetic_fixture"}

    layer_summaries: dict[int, dict[str, Any]] = {}
    best_layer = target_layers[0]
    best_auc = -1.0

    for layer in target_layers:
        if live:
            subfolder = (
                f"{sae_spec.site}/layer_{layer}_width_{sae_spec.width}_l0_{sae_spec.l0_tier}"
            )
            sae = load_published_gemma_scope_2_sae(
                sae_spec.hf_repo, subfolder, layer, revision=sae_spec.revision
            )
        else:
            x_tmp = acts_by_layer[layer]
            sae = build_synthetic_sae(
                d_model=x_tmp.shape[1],
                d_sae=256,
                true_direction=bundle.true_direction,  # type: ignore[possibly-undefined]
                layer=layer,
                seed=seed + layer,
            )
        summary = analyze_sae_features(sae, acts_by_layer[layer], y_all, seed=seed)
        layer_summaries[layer] = summary
        if float(summary["top_feature_auroc"]) > best_auc:
            best_auc = float(summary["top_feature_auroc"])
            best_layer = layer

    best_sum = layer_summaries[best_layer]
    elapsed_hours = (time.perf_counter() - t0) / 3600.0
    compute = build_compute_summary(hw_profile, elapsed_hours)

    results = RunResults(
        suite=f"sae_{model_alias}_{'live' if live else 'offline'}",
        suite_kind="offline",
        dataset_version="1.0.0",
        dataset_sha256=dataset_sha,
        commit_sha=current_commit_sha(),
        timestamp=utc_now_iso(),
        inspect_version=str(inspect_ai.__version__),
        model_aliases={model_alias: model_ref, "sae_dictionary": sae_spec.hf_repo},
        numerics_mode=numerics_mode,
        price_table_date=prices_cfg.price_table_date,
        metrics=[
            MetricResult(
                name="sae_top_feature_auroc",
                role="gated",
                value=float(best_sum["top_feature_auroc"]),
                ci_low=float(best_sum["top_feature_auroc_ci"][0]),
                ci_high=float(best_sum["top_feature_auroc_ci"][1]),
                ci_method="stratified_bootstrap",
                resamples=5000,
                n=len(y_all),
                seeds=[seed],
            ),
            MetricResult(
                name="sae_reconstruction_cosine",
                role="invariant",
                value=float(best_sum["reconstruction_cosine"]),
                ci_low=float(best_sum["reconstruction_cosine"]),
                ci_high=float(best_sum["reconstruction_cosine"]),
                ci_method="point_estimate",
                resamples=0,
                n=len(y_all),
                seeds=[seed],
            ),
        ],
        compute=compute,
        environment=env_info,
        run_config={"model_alias": model_alias, "live": live, "custom_sae_training": False},
        gemma_scope_2={
            "hf_repo": sae_spec.hf_repo,
            "site": sae_spec.site,
            "architecture": sae_spec.architecture,
            "width": sae_spec.width,
            "l0_tier": sae_spec.l0_tier,
            "custom_saelens_training": False,
            "best_layer": best_layer,
            "layers": layer_summaries,
        },
    )

    target_dir = out_dir or (RESULTS_DIR / "sae")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "results.json").write_text(
        results.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    append_cost_ledger(
        stage="sae",
        model_id=sae_spec.hf_repo,
        compute=compute,
        ledger_path=(out_dir.parent / "cost_ledger.csv" if out_dir is not None else None),
    )
    return results
