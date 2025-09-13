"""Unit and Hypothesis property tests for statistical estimators and FPR calibration."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import roc_auc_score

from probescope.stats import (
    benjamini_hochberg_fdr,
    bootstrap_metric_ci,
    mcnemar_exact,
    minimum_detectable_effect,
    paired_bootstrap_delta,
    safe_roc_auc,
    threshold_at_fpr,
    tpr_at_fixed_fpr,
    wilson_interval,
)


@given(n=st.integers(min_value=1, max_value=500), k_ratio=st.floats(min_value=0.0, max_value=1.0))
@settings(max_examples=40)
def test_wilson_interval_bounds(n: int, k_ratio: float) -> None:
    k = min(n, max(0, round(n * k_ratio)))
    est = wilson_interval(k, n)
    assert 0.0 <= est.ci_low <= est.value <= est.ci_high <= 1.0
    assert est.n == n
    assert est.method == "wilson"


def test_bootstrap_ci_and_paired_delta() -> None:
    rng = np.random.default_rng(7)
    y = np.asarray([0] * 60 + [1] * 60, dtype=np.int64)
    score_strong = np.concatenate([rng.normal(0.0, 0.5, 60), rng.normal(2.2, 0.5, 60)])
    score_weak = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(0.4, 1.0, 60)])

    auc_s = bootstrap_metric_ci(y, score_strong, safe_roc_auc, n_resamples=500, seed=42)
    assert 0.9 <= auc_s.value <= 1.0
    assert auc_s.ci_low <= auc_s.value <= auc_s.ci_high

    cmp_res = paired_bootstrap_delta(
        y, score_strong, score_weak, safe_roc_auc, n_resamples=500, seed=42
    )
    assert cmp_res.delta > 0.15
    assert cmp_res.ci_low <= cmp_res.delta <= cmp_res.ci_high
    assert cmp_res.p_value < 0.05


def test_fixed_fpr_threshold_calibration() -> None:
    rng = np.random.default_rng(11)
    val_neg = rng.uniform(0.0, 1.0, size=200)
    th_1 = threshold_at_fpr(val_neg, 0.01)
    th_3 = threshold_at_fpr(val_neg, 0.03)
    assert th_1 >= th_3

    y_test = np.asarray([0] * 100 + [1] * 100, dtype=np.int64)
    scores_test = np.concatenate([rng.uniform(0.0, 0.9, 100), rng.uniform(0.6, 1.0, 100)])
    est, realized_fpr, _ = tpr_at_fixed_fpr(
        y_test, scores_test, 0.03, val_neg_scores=val_neg, n_resamples=400, seed=11
    )
    assert 0.0 <= realized_fpr <= 0.10
    assert est.ci_low <= est.value <= est.ci_high


def test_mcnemar_mde_and_fdr() -> None:
    y = np.asarray([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    a = np.asarray([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    b = np.asarray([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    p_val, b01, b10 = mcnemar_exact(y, a, b)
    assert b01 == 0 and b10 == 4 and p_val <= 0.15
    assert 0.0 < minimum_detectable_effect(100, 0.5) < 0.3

    rej, q = benjamini_hochberg_fdr([1e-4, 0.002, 0.5, 0.9], alpha=0.05)
    assert rej == [True, True, False, False]
    assert len(q) == 4


def test_safe_roc_auc_matches_sklearn_with_ties() -> None:
    y = np.asarray([0, 1, 0, 1, 1, 0, 0, 1, 1, 0], dtype=np.int64)
    scores = np.asarray([0.2, 0.8, 0.5, 0.5, 0.9, 0.1, 0.5, 0.7, 0.8, 0.3], dtype=np.float64)
    assert abs(safe_roc_auc(y, scores) - float(roc_auc_score(y, scores))) < 1e-12
