"""Held-out metrics, same-site resampling and feature attribution for REEF911."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from .preprocessing import FEATURES


PAIRED_METRICS = ["f1", "recall", "roc_auc", "precision", "fnr"]
PAIRS = [("A", "B"), ("C", "D")]


def evaluate(estimator, X, y, identity):
    """Use default class decisions for F1 and continuous scores for ranking metrics."""
    start = perf_counter()
    pred = estimator.predict(X)
    elapsed = perf_counter() - start
    # Linear SVM has a signed distance. Other models supply scores from predict_proba.
    if hasattr(estimator, "predict_proba"):
        score = estimator.predict_proba(X)[:, 1]
    else:
        score = estimator.decision_function(X)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    summary = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "average_precision": average_precision_score(y, score),
        "fnr": fn / (fn + tp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "predict_s": elapsed,
    }
    report = classification_report(y, pred, output_dict=True, zero_division=0)
    reports = pd.DataFrame(report).T.drop(index="accuracy").rename(columns={"f1-score": "f1"})
    reports = reports.rename_axis("label").reset_index()
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    predictions = identity.copy()
    predictions["prediction"] = pred
    predictions["score"] = score
    predictions["outcome"] = np.array(["TN", "FP", "FN", "TP"])[2 * y + pred]
    tables = {
        "reports": reports,
        "roc": pd.DataFrame({"fpr": fpr, "tpr": tpr}),
        "pr": pd.DataFrame({"recall": recall, "precision": precision}),
        "predictions": predictions,
    }
    return summary, tables


def explain(estimator, X, y, model, seed):
    """Estimate F1 loss from shuffling each feature, conditional on the fitted pipeline."""
    names = estimator["prep"].get_feature_names_out()
    perm = permutation_importance(
        estimator, X, y, scoring="f1", n_repeats=5, random_state=seed, n_jobs=1
    )
    result = pd.DataFrame({
        "feature": X.columns, "permutation": perm.importances_mean,
        "permutation_sd": perm.importances_std,
    }).set_index("feature")
    clf = estimator["clf"]
    if model == "RF":
        result["impurity"] = pd.Series(clf.feature_importances_, index=names)
    elif model == "LR":
        result["coefficient"] = pd.Series(clf.coef_[0], index=names)
        result["odds_ratio"] = np.exp(result["coefficient"])
    return result.reset_index()


def error_profiles(predictions):
    """Compare observed predictor medians among hits, misses and false alarms."""
    groups = predictions.groupby(["experiment", "model", "outcome"], sort=False)
    profiles = groups[FEATURES["D"]].median()
    profiles.insert(0, "count", groups.size())
    return profiles.reset_index()


def _resampled_metrics(y, pred, score, weights):
    """Metrics for a batch of site draws, using multiplicities instead of row copies.

    Weighted ROC-AUC is the fraction of positive-negative pairs ordered correctly.
    Pool all equal scores before counting wins, awarding a half win for each tie.
    Rows of weights must contain both outcome classes.
    """
    positives = weights @ y
    negatives = weights.sum(axis=1) - positives
    calls = weights @ pred
    tp = weights @ (y * pred)
    recall = tp / positives
    precision = np.divide(tp, calls, out=np.zeros(len(tp)), where=calls > 0)
    f1 = 2 * tp / (positives + calls)

    order = np.argsort(score)
    boundaries = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    ranked = weights[:, order]
    pos = np.add.reduceat(ranked * y[order], boundaries, axis=1)
    neg = np.add.reduceat(ranked, boundaries, axis=1) - pos
    wins = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1)
    auc = wins / (positives * negatives)
    return np.column_stack([f1, recall, auc, precision, 1 - recall])


def ablation(scores, predictions, n_boot=1000, seed=42):
    """Paired percentile intervals for absolute changes on held-out sites.

    One bootstrap draw resamples entire site groups with replacement. All models and
    feature sets receive the same draws. No model is refitted on the test partition.
    """
    if n_boot < 1:
        raise ValueError("At least one bootstrap draw is required.")
    data = {}
    reference = None
    for key, frame in predictions.groupby(["experiment", "model"], sort=False):
        frame = frame.sort_values("row_id")
        ids = frame[["row_id", "site_group", "target"]].reset_index(drop=True)
        if reference is None:
            reference = ids
        elif not ids.equals(reference):
            raise ValueError("Predictions must have identical held-out rows and labels.")
        data[key] = (frame.prediction.to_numpy(dtype=int), frame.score.to_numpy())

    y = reference.target.to_numpy(dtype=int)
    sites, row_site = np.unique(reference.site_group.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in data}
    # Limit working memory even when the test partition contains thousands of reefs.
    n_sites = len(sites)
    for i in range(0, n_boot, 64):
        size = min(64, n_boot - i)
        sampled = rng.integers(0, n_sites, size=(size, n_sites))
        counts = np.array([np.bincount(s, minlength=n_sites) for s in sampled])
        weights = counts[:, row_site]
        present = weights @ y
        weights = weights[(present > 0) & (present < weights.sum(axis=1))]
        if not len(weights):
            continue
        for key, (pred, score) in data.items():
            draws[key].append(_resampled_metrics(y, pred, score, weights))
    observed = scores.set_index(["experiment", "model"])[PAIRED_METRICS]
    rows = []
    for model in scores.model.unique():
        for before, after in PAIRS:
            a, b = (before, model), (after, model)
            if not draws[a]:
                raise ValueError("No bootstrap samples contained both classes.")
            diff = np.vstack(draws[b]) - np.vstack(draws[a])
            lo, hi = np.quantile(diff, [0.025, 0.975], axis=0)
            change = observed.loc[b] - observed.loc[a]
            for j, metric in enumerate(PAIRED_METRICS):
                rows.append({
                    "comparison": after + "-" + before, "model": model,
                    "metric": metric, "delta": change[metric],
                    "ci_low": lo[j], "ci_high": hi[j], "valid_draws": len(diff),
                })
    return pd.DataFrame(rows)
