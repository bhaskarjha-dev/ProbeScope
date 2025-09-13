"""Statistical inference: Wilson CIs, stratified/paired bootstrap, McNemar, MDE, and FPR calibration."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest, rankdata
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


@dataclass(frozen=True)
class IntervalEstimate:
    value: float
    ci_low: float
    ci_high: float
    n: int
    method: str
    resamples: int


@dataclass(frozen=True)
class PairedComparison:
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    test_name: str
    cohens_dz: float | None
    mde_80: float


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> IntervalEstimate:
    """Compute binomial proportion with Wilson score interval."""
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must be in [0, {n}]")
    lo, hi = proportion_confint(count=successes, nobs=n, alpha=alpha, method="wilson")
    val = successes / n
    lo_f = max(0.0, min(val, float(lo)))
    hi_f = min(1.0, max(val, float(hi)))
    return IntervalEstimate(
        value=val,
        ci_low=lo_f,
        ci_high=hi_f,
        n=n,
        method="wilson",
        resamples=0,
    )


def safe_roc_auc(y_true: NDArray[np.int64], y_score: NDArray[np.float64]) -> float:
    """Compute exact Mann-Whitney U ROC AUC with tie-averaging, safe on single-class arrays."""
    pos_mask = y_true == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_score, method="average")
    rank_sum = float(np.sum(ranks[pos_mask]))
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_metric_ci(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
    metric_fn: Callable[[NDArray[np.int64], NDArray[np.float64]], float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    stratify: bool = True,
) -> IntervalEstimate:
    """Compute percentile bootstrap CI for any binary score metric."""
    n = len(y_true)
    if n <= 1 or len(y_score) != n:
        raise ValueError("y_true and y_score must share length >= 2")
    point = float(metric_fn(y_true, y_score))
    rng = np.random.default_rng(seed)

    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    can_stratify = stratify and len(pos_idx) > 0 and len(neg_idx) > 0

    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        if can_stratify:
            p_draw = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            n_draw = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([p_draw, n_draw])
        else:
            idx = rng.integers(0, n, size=n)
        samples[i] = float(metric_fn(y_true[idx], y_score[idx]))

    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)
    lo = float(np.percentile(samples, q_lo))
    hi = float(np.percentile(samples, q_hi))
    return IntervalEstimate(
        value=point,
        ci_low=min(point, lo),
        ci_high=max(point, hi),
        n=n,
        method="stratified_bootstrap" if can_stratify else "bootstrap",
        resamples=n_resamples,
    )


def paired_bootstrap_delta(
    y_true: NDArray[np.int64],
    score_a: NDArray[np.float64],
    score_b: NDArray[np.float64],
    metric_fn: Callable[[NDArray[np.int64], NDArray[np.float64]], float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedComparison:
    """Paired bootstrap CI for metric(A) - metric(B) and two-sided bootstrap p-value."""
    n = len(y_true)
    if len(score_a) != n or len(score_b) != n or n < 2:
        raise ValueError("Arrays must share length >= 2")

    val_a = float(metric_fn(y_true, score_a))
    val_b = float(metric_fn(y_true, score_b))
    delta = val_a - val_b

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    can_stratify = len(pos_idx) > 0 and len(neg_idx) > 0

    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        if can_stratify:
            p_draw = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            n_draw = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([p_draw, n_draw])
        else:
            idx = rng.integers(0, n, size=n)
        deltas[i] = float(metric_fn(y_true[idx], score_a[idx])) - float(
            metric_fn(y_true[idx], score_b[idx])
        )

    lo = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))
    p_less = float(np.mean(deltas <= 0.0))
    p_greater = float(np.mean(deltas >= 0.0))
    p_val = min(1.0, 2.0 * min(p_less, p_greater))

    diff = score_a - score_b
    sd = float(np.std(diff, ddof=1))
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else None
    mde = minimum_detectable_effect(n=n, baseline_rate=max(0.01, min(0.99, abs(val_b))))
    return PairedComparison(
        delta=delta,
        ci_low=min(delta, lo),
        ci_high=max(delta, hi),
        p_value=p_val,
        test_name="paired_bootstrap",
        cohens_dz=dz,
        mde_80=mde,
    )


def mcnemar_exact(
    y_true: NDArray[np.int64],
    pred_a: NDArray[np.int64],
    pred_b: NDArray[np.int64],
) -> tuple[float, int, int]:
    """Exact binomial McNemar test on correctness indicators (returns p_value, b01, b10)."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b10 = int(np.sum(correct_a & ~correct_b))
    b01 = int(np.sum(~correct_a & correct_b))
    total = b10 + b01
    if total == 0:
        return 1.0, b01, b10
    res = binomtest(min(b10, b01), n=total, p=0.5, alternative="two-sided")
    return float(res.pvalue), b01, b10


def minimum_detectable_effect(
    n: int,
    baseline_rate: float = 0.5,
    *,
    power: float = 0.80,
    alpha: float = 0.05,
) -> float:
    """Two-sided proportion MDE at 80% power from normal approximation."""
    if n <= 0:
        raise ValueError("n must be positive")
    from scipy.stats import norm

    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    p = max(0.005, min(0.995, baseline_rate))
    return float((z_alpha + z_beta) * math.sqrt(2.0 * p * (1.0 - p) / n))


def threshold_at_fpr(neg_scores: NDArray[np.float64], target_fpr: float) -> float:
    """Return score threshold calibrated on validation negatives to achieve <= target_fpr."""
    if len(neg_scores) == 0:
        raise ValueError("neg_scores must be non-empty")
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must lie in (0, 1), got {target_fpr}")
    quantile = 1.0 - target_fpr
    return float(np.quantile(neg_scores, quantile, method="higher"))


def tpr_at_fixed_fpr(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
    target_fpr: float,
    *,
    val_neg_scores: NDArray[np.float64] | None = None,
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[IntervalEstimate, float, float]:
    """Compute detection TPR [95% CI] at calibrated FPR threshold and realized test FPR."""
    neg_ref = val_neg_scores if val_neg_scores is not None else y_score[y_true == 0]
    thresh = threshold_at_fpr(neg_ref, target_fpr)

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    pos_scores = y_score[pos_mask]
    neg_test_scores = y_score[neg_mask]

    if len(pos_scores) == 0:
        raise ValueError("Need at least 1 positive sample")

    pos_hits = (pos_scores >= thresh).astype(np.int64)
    realized_fpr = float(np.mean(neg_test_scores >= thresh)) if len(neg_test_scores) > 0 else 0.0

    rng = np.random.default_rng(seed)
    point = float(np.mean(pos_hits))
    if n_resamples > 0 and len(pos_hits) > 1:
        boot = np.empty(n_resamples, dtype=np.float64)
        for i in range(n_resamples):
            draw = rng.integers(0, len(pos_hits), size=len(pos_hits))
            boot[i] = float(np.mean(pos_hits[draw]))
        lo = float(np.percentile(boot, 2.5))
        hi = float(np.percentile(boot, 97.5))
        est = IntervalEstimate(
            value=point,
            ci_low=min(point, lo),
            ci_high=max(point, hi),
            n=len(pos_hits),
            method="bootstrap_at_locked_threshold",
            resamples=n_resamples,
        )
    else:
        est = wilson_interval(int(np.sum(pos_hits)), len(pos_hits))
    return est, realized_fpr, thresh


def benjamini_hochberg_fdr(
    p_values: list[float], alpha: float = 0.05
) -> tuple[list[bool], list[float]]:
    """Apply Benjamini-Hochberg FDR adjustment across feature tests."""
    if not p_values:
        return [], []
    rejected, pvals_corr, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
    return [bool(x) for x in rejected], [float(x) for x in pvals_corr]


def multi_seed_summary(values: list[float]) -> tuple[float, float, float]:
    """Return mean, std, and min/max spread across random seeds."""
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
        float(np.max(arr) - np.min(arr)),
    )
