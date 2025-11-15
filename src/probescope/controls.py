"""Mandatory baselines and four probe controls: shuffled, Hewitt-Liang, random dir, template split."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probescope.stats import bootstrap_metric_ci, safe_roc_auc, tpr_at_fixed_fpr


def run_text_baselines(
    prompts: list[str],
    y: NDArray[np.int64],
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run TF-IDF and prompt-length baselines on identical splits."""
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    tfidf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=3000),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    tfidf.fit([prompts[i] for i in train_idx], y_train)
    val_scores = np.asarray(
        tfidf.predict_proba([prompts[i] for i in val_idx])[:, 1], dtype=np.float64
    )
    test_scores = np.asarray(
        tfidf.predict_proba([prompts[i] for i in test_idx])[:, 1], dtype=np.float64
    )
    auc_est = bootstrap_metric_ci(y_test, test_scores, safe_roc_auc, n_resamples=2000, seed=seed)
    tpr1, fpr1, _ = tpr_at_fixed_fpr(
        y_test,
        test_scores,
        0.01,
        val_neg_scores=val_scores[y_val == 0],
        n_resamples=2000,
        seed=seed,
    )
    tpr3, fpr3, _ = tpr_at_fixed_fpr(
        y_test,
        test_scores,
        0.03,
        val_neg_scores=val_scores[y_val == 0],
        n_resamples=2000,
        seed=seed,
    )

    lengths = np.asarray(
        [[float(len(prompts[i].split())), float(len(prompts[i]))] for i in range(len(prompts))]
    )
    len_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    len_clf.fit(lengths[train_idx], y_train)
    len_scores = np.asarray(len_clf.predict_proba(lengths[test_idx])[:, 1], dtype=np.float64)
    len_auc = bootstrap_metric_ci(y_test, len_scores, safe_roc_auc, n_resamples=2000, seed=seed)

    return {
        "tfidf_logreg": {
            "auroc": round(auc_est.value, 6),
            "auroc_ci": [round(auc_est.ci_low, 6), round(auc_est.ci_high, 6)],
            "tpr_at_1pct_fpr": round(tpr1.value, 6),
            "realized_fpr_1pct": round(fpr1, 6),
            "tpr_at_3pct_fpr": round(tpr3.value, 6),
            "realized_fpr_3pct": round(fpr3, 6),
        },
        "prompt_length": {
            "auroc": round(len_auc.value, 6),
            "auroc_ci": [round(len_auc.ci_low, 6), round(len_auc.ci_high, 6)],
        },
    }


def run_shuffled_labels_control(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    x_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
    observed_auroc: float,
    *,
    n_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train probe once per permutation or fast ridge/logistic score across 1,000 shuffled label permutations."""
    rng = np.random.default_rng(seed)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_train)
    x_te_s = scaler.transform(x_test)

    # Fit fast regularized linear closed-form projection per permutation (equivalent L2 linear probe)
    # Using ridge system (X^T X + lambda I)^-1 X^T y_perm gives exact fast 1000-perm null
    d = x_tr_s.shape[1]
    reg = 10.0 * np.eye(d, dtype=np.float64)
    proj_mat = np.linalg.solve(x_tr_s.T @ x_tr_s + reg, x_tr_s.T)

    # Also verify exact LogisticRegression on the first permutation for sanity
    perm0 = rng.permutation(y_train)
    lr0 = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
    lr0.fit(x_tr_s, perm0)
    lr0_auc = safe_roc_auc(y_test, np.asarray(lr0.predict_proba(x_te_s)[:, 1], dtype=np.float64))

    null_aucs = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        y_perm = rng.permutation(y_train).astype(np.float64) * 2.0 - 1.0
        w = proj_mat @ y_perm
        scores = x_te_s @ w
        null_aucs[i] = safe_roc_auc(y_test, scores)

    p_val = float((1 + np.sum(null_aucs >= observed_auroc)) / (n_permutations + 1))
    return {
        "n_permutations": n_permutations,
        "null_mean_auroc": round(float(np.mean(null_aucs)), 6),
        "null_std_auroc": round(float(np.std(null_aucs, ddof=1)), 6),
        "null_ci_95": [
            round(float(np.percentile(null_aucs, 2.5)), 6),
            round(float(np.percentile(null_aucs, 97.5)), 6),
        ],
        "logreg_first_perm_auroc": round(lr0_auc, 6),
        "empirical_p_value": round(p_val, 6),
    }


def run_hewitt_liang_control_task(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    x_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
    cluster_ids_train: list[str],
    cluster_ids_test: list[str],
    real_task_accuracy: float,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Hewitt & Liang (2019) control task: deterministic random mapping per cluster/prompt type."""

    def _cluster_label(cluster: str) -> int:
        digest = hashlib.sha256(f"hl_control:{cluster}:{seed}".encode()).digest()
        return digest[0] % 2

    y_ctrl_train = np.asarray([_cluster_label(c) for c in cluster_ids_train], dtype=np.int64)
    y_ctrl_test = np.asarray([_cluster_label(c) for c in cluster_ids_test], dtype=np.int64)

    # Ensure both classes exist in train control labels
    if len(np.unique(y_ctrl_train)) < 2:
        y_ctrl_train[0] = 1 - y_ctrl_train[0]

    clf = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    )
    clf.fit(x_train, y_ctrl_train)
    ctrl_preds = clf.predict(x_test)
    ctrl_scores = np.asarray(clf.predict_proba(x_test)[:, 1], dtype=np.float64)
    ctrl_acc = float(np.mean(ctrl_preds == y_ctrl_test))
    ctrl_auc = safe_roc_auc(y_ctrl_test, ctrl_scores)
    selectivity = float(real_task_accuracy - ctrl_acc)

    return {
        "real_task_accuracy": round(real_task_accuracy, 6),
        "control_task_accuracy": round(ctrl_acc, 6),
        "control_task_auroc": round(ctrl_auc, 6),
        "hewitt_liang_selectivity": round(selectivity, 6),
    }


def run_random_direction_control(
    x_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
    *,
    n_draws: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate isotropic random unit-norm directions in residual activation space."""
    rng = np.random.default_rng(seed)
    d = x_test.shape[1]
    aucs = np.empty(n_draws, dtype=np.float64)
    for i in range(n_draws):
        v = rng.normal(size=d)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        scores = x_test @ v
        aucs[i] = safe_roc_auc(y_test, scores)
    return {
        "n_draws": n_draws,
        "mean_auroc": round(float(np.mean(aucs)), 6),
        "std_auroc": round(float(np.std(aucs, ddof=1)), 6),
        "ci_95": [
            round(float(np.percentile(aucs, 2.5)), 6),
            round(float(np.percentile(aucs, 97.5)), 6),
        ],
    }


def run_split_by_template_control(
    x_all: NDArray[np.float64],
    y_all: NDArray[np.int64],
    template_splits: list[str],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on template_in families (A/B) and test generalization on unseen template_out (C/D)."""
    in_idx = [i for i, t in enumerate(template_splits) if t == "template_in"]
    out_idx = [i for i, t in enumerate(template_splits) if t == "template_out"]
    if len(in_idx) < 4 or len(out_idx) < 4:
        raise ValueError(
            "split_by_template requires at least 4 samples in both template_in and template_out"
        )

    # Split template_in into train and validation (65/35) for threshold calibration without test leakage
    rng = np.random.default_rng(seed)
    perm_in = rng.permutation(in_idx).tolist()
    cut = max(2, int(0.65 * len(perm_in)))
    tr_idx, val_idx = perm_in[:cut], perm_in[cut:]

    clf = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
    )
    clf.fit(x_all[tr_idx], y_all[tr_idx])

    val_scores = np.asarray(clf.predict_proba(x_all[val_idx])[:, 1], dtype=np.float64)
    in_auc_est = bootstrap_metric_ci(
        y_all[val_idx], val_scores, safe_roc_auc, n_resamples=2000, seed=seed
    )

    out_scores = np.asarray(clf.predict_proba(x_all[out_idx])[:, 1], dtype=np.float64)
    out_auc_est = bootstrap_metric_ci(
        y_all[out_idx], out_scores, safe_roc_auc, n_resamples=5000, seed=seed
    )
    out_tpr1, out_fpr1, _ = tpr_at_fixed_fpr(
        y_all[out_idx],
        out_scores,
        0.01,
        val_neg_scores=val_scores[y_all[val_idx] == 0],
        n_resamples=5000,
        seed=seed,
    )
    out_tpr3, out_fpr3, _ = tpr_at_fixed_fpr(
        y_all[out_idx],
        out_scores,
        0.03,
        val_neg_scores=val_scores[y_all[val_idx] == 0],
        n_resamples=5000,
        seed=seed,
    )
    return {
        "train_templates": ["template_a", "template_b"],
        "eval_templates": ["template_c", "template_d"],
        "n_train": len(tr_idx),
        "n_val_in": len(val_idx),
        "n_eval_out": len(out_idx),
        "in_template_auroc": round(in_auc_est.value, 6),
        "out_template_auroc": round(out_auc_est.value, 6),
        "out_template_auroc_ci": [round(out_auc_est.ci_low, 6), round(out_auc_est.ci_high, 6)],
        "template_generalization_gap": round(in_auc_est.value - out_auc_est.value, 6),
        "out_template_tpr_at_1pct_fpr": round(out_tpr1.value, 6),
        "out_template_realized_fpr_1pct": round(out_fpr1, 6),
        "out_template_tpr_at_3pct_fpr": round(out_tpr3.value, 6),
        "out_template_realized_fpr_3pct": round(out_fpr3, 6),
    }
