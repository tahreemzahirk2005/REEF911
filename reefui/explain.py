"""Explanations computed from the fitted pipelines themselves — nothing estimated by hand."""
import numpy as np
import pandas as pd


def probability(pipeline, row):
    X = row.loc[:, pipeline.feature_names_in_]
    return float(pipeline.predict_proba(X)[0, 1])


def logit_terms(pipeline, row):
    """Exact additive log-odds decomposition of a fitted logistic regression.

    Each term is (transformed, standardised input) × coefficient, so a term is the
    contribution relative to the training-fold centre. Intercept + terms equals the
    pipeline's decision function; this is asserted.
    """
    X = row.loc[:, pipeline.feature_names_in_]
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    if list(clf.classes_) != [0, 1] or len(X) != 1:
        raise ValueError("Expected a binary logistic model and one observation.")
    transformed = np.asarray(prep.transform(X)).ravel()
    terms = pd.Series(transformed * clf.coef_[0], index=prep.get_feature_names_out())
    intercept = float(clf.intercept_[0])
    np.testing.assert_allclose(intercept + terms.sum(), pipeline.decision_function(X)[0], atol=1e-8)
    return intercept, terms.reindex(terms.abs().sort_values(ascending=False).index)


def median_swap(pipeline, row, reference):
    """Local sensitivity for any model: probability change when one input is replaced
    by the training median while all others stay as entered.

    Positive values mean the entered value raises the probability relative to a
    typical training survey. These are one-at-a-time, model-specific effects; they
    need not add up to the total and they do not imply causation.
    """
    cols = list(pipeline.feature_names_in_)
    X = row.loc[:, cols]
    batch = pd.concat([X] * (len(cols) + 1), ignore_index=True)
    for i, c in enumerate(cols, start=1):
        batch.loc[i, c] = reference[c]
    probs = pipeline.predict_proba(batch)[:, 1]
    effect = pd.Series(probs[0] - probs[1:], index=cols)
    return float(probs[0]), effect.reindex(effect.abs().sort_values(ascending=False).index)


def presets(frame):
    """Measured surveys nearest to chosen quantiles of chlorophyll-a or heat stress."""
    out = {}
    for name, col, q in [("Typical reef · median chlorophyll-a", "chlor_a", 0.50),
                         ("Clear, low-productivity water · Chl-a 10th pct.", "chlor_a", 0.10),
                         ("Productive water · Chl-a 90th pct.", "chlor_a", 0.90),
                         ("Severe heat stress · DHW 95th pct.", "TSA_DHW", 0.95),
                         ("No accumulated heat · DHW 25th pct.", "TSA_DHW", 0.25)]:
        f = frame.sort_values([col, "chlor_a"], kind="stable").reset_index(drop=True)
        out[name] = f.iloc[round((len(f) - 1) * q)]
    return out
