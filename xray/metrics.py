"""
SECTION — EVALUATION METRICS, CALIBRATION, STATISTICAL TESTS
================================================================
Phase 6/7 (full metric suite, proper one-vs-rest multiclass ROC/PR),
Phase 8 (calibration/ECE/Brier), Phase 9 (bootstrap CI, paired bootstrap,
McNemar, DeLong).

Design note: every function here takes plain numpy arrays (y_true / y_pred /
y_prob) rather than framework objects, so the same code path evaluates
individual models AND ensembles (Phase 10) without duplication.
"""
import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


# ============================================================
# Phase 7 — per-class sensitivity / specificity
# ============================================================
def per_class_sensitivity_specificity(y_true, y_pred, num_classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    total = cm.sum()
    sens, spec = [], []
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        sens.append(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0)
        spec.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
    return np.array(sens), np.array(spec)


def compute_full_metrics(y_true, y_pred, y_prob, class_names):
    """Everything Phase 6/7 ask for, for one model or one ensemble method."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    num_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(num_classes)))

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }

    sens, spec = per_class_sensitivity_specificity(y_true, y_pred, num_classes)
    for i, cn in enumerate(class_names):
        metrics[f"sensitivity_{cn}"] = float(sens[i])
        metrics[f"specificity_{cn}"] = float(spec[i])

    # Proper one-vs-rest per-class ROC-AUC / PR-AUC (Phase 7: avoid the
    # misleading flattened/raveled multiclass ROC the original script used).
    roc_aucs, pr_aucs = [], []
    for i, cn in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            # class absent (or universally present) in y_true — AUC undefined
            roc_aucs.append(np.nan)
            pr_aucs.append(np.nan)
            continue
        roc_auc_i = roc_auc_score(y_bin[:, i], y_prob[:, i])
        pr_auc_i = average_precision_score(y_bin[:, i], y_prob[:, i])
        roc_aucs.append(roc_auc_i)
        pr_aucs.append(pr_auc_i)
        metrics[f"roc_auc_{cn}"] = float(roc_auc_i)
        metrics[f"pr_auc_{cn}"] = float(pr_auc_i)

    metrics["macro_roc_auc"] = float(np.nanmean(roc_aucs))
    metrics["macro_pr_auc"] = float(np.nanmean(pr_aucs))
    return metrics


# ============================================================
# Phase 9 — Bootstrap confidence intervals (generic over any metric_fn)
# ============================================================
def bootstrap_ci(y_true, y_pred, metric_fn=None, n_iterations=1000, ci=95, seed=42):
    """metric_fn(y_true, y_pred) -> float. Defaults to macro-F1 (the primary
    selection metric, Phase 6), not accuracy, unlike the original script."""
    if metric_fn is None:
        metric_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)

    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    scores = []
    for _ in range(n_iterations):
        idx = rng.randint(0, n, n)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))

    scores = np.array(scores)
    lower = np.percentile(scores, (100 - ci) / 2)
    upper = np.percentile(scores, 100 - (100 - ci) / 2)
    return float(np.mean(scores)), float(lower), float(upper)


def paired_bootstrap_diff(y_true, pred_a, pred_b, metric_fn=None, n_iterations=1000, ci=95, seed=42):
    """Bootstrap CI + two-sided p-value for the difference metric(a) - metric(b)
    on the SAME resampled test indices each iteration (paired comparison)."""
    if metric_fn is None:
        metric_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)

    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    n = len(y_true)

    diffs = np.empty(n_iterations)
    for i in range(n_iterations):
        idx = rng.randint(0, n, n)
        diffs[i] = metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx])

    lower = np.percentile(diffs, (100 - ci) / 2)
    upper = np.percentile(diffs, 100 - (100 - ci) / 2)
    observed = metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b)
    p_value = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {
        "observed_diff": float(observed),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "p_value": p_value,
    }


# ============================================================
# Phase 9 — McNemar's test (paired classification outcomes)
# ============================================================
def mcnemar_test(y_true, pred_a, pred_b):
    """Continuity-corrected McNemar test on the discordant-pair counts
    between two models' correctness on the SAME test samples. Appropriate
    here because both models are evaluated on identical paired examples."""
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)

    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n_disc = b + c

    if n_disc == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}

    statistic = (abs(b - c) - 1) ** 2 / n_disc
    p_value = float(sp_stats.chi2.sf(statistic, df=1))
    return {"b": b, "c": c, "statistic": float(statistic), "p_value": p_value}


# ============================================================
# Phase 9 — DeLong test for two correlated binary/one-vs-rest AUCs.
# Standard fast-DeLong algorithm (Sun & Xu, 2014). Valid ONLY for a paired
# comparison on the same samples with a binary (or one-vs-rest) label — do
# not use it as a substitute for a genuine multiclass test.
# ============================================================
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted_transposed, label_1_count):
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    positive_examples = preds_sorted_transposed[:, :m]
    negative_examples = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true_binary, prob_a, prob_b):
    """Paired DeLong test comparing two models' AUC on the same binary
    (or one-vs-rest) labels. Requires both classes present."""
    y_true_binary = np.asarray(y_true_binary)
    if len(np.unique(y_true_binary)) < 2:
        raise ValueError("delong_roc_test requires both classes present in y_true_binary")

    order = np.argsort(-y_true_binary, kind="mergesort")
    y_sorted = y_true_binary[order]
    m = int(np.sum(y_sorted == 1))
    preds = np.vstack([np.asarray(prob_a)[order], np.asarray(prob_b)[order]])
    aucs, cov = _fast_delong(preds, m)

    l = np.array([1.0, -1.0])
    var = float(l.dot(cov).dot(l))
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": 0.0, "p_value": 1.0}

    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p_value = float(2 * sp_stats.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p_value": p_value}


# ============================================================
# Phase 8 — Calibration: ECE + Brier score
# ============================================================
def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    bin_stats = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)

        count = int(mask.sum())
        if count == 0:
            bin_stats.append({"bin_lower": lo, "bin_upper": hi, "count": 0,
                               "avg_confidence": None, "accuracy": None})
            continue

        bin_acc = float(accuracies[mask].mean())
        bin_conf = float(confidences[mask].mean())
        weight = count / n
        ece += weight * abs(bin_acc - bin_conf)
        bin_stats.append({"bin_lower": lo, "bin_upper": hi, "count": count,
                           "avg_confidence": bin_conf, "accuracy": bin_acc})

    return float(ece), bin_stats


def multiclass_brier_score(y_true, y_prob, num_classes):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_onehot = np.eye(num_classes)[y_true]
    return float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))


# ============================================================
# Phase 9 — multiple-comparison correction
# ============================================================
def holm_bonferroni_correction(p_values):
    """Holm-Bonferroni step-down correction: controls family-wise error rate
    across a set of pairwise significance tests without being as conservative
    as plain Bonferroni. Use this whenever reporting p-values from more than
    one pairwise model comparison at once (Phase 9's "appropriate
    multiple-comparison considerations")."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    corrected = np.empty(n)
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = (n - rank) * p_values[idx]
        adj = max(adj, prev)
        adj = min(adj, 1.0)
        corrected[idx] = adj
        prev = adj
    return corrected
