"""Train and audit the four paired REEF911 experiments."""
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .evaluation import ablation, error_profiles, evaluate, explain
from .preprocessing import FEATURES, make_split, preprocessor, validate_cohort


def candidates(seed, smallest_training_fold):
    """Small, identical searches in A-D. The class-prior reference stays fixed."""
    ks = [k for k in (5, 15, 35) if k <= smallest_training_fold]
    return {
        "Dummy": (DummyClassifier(strategy="prior"), {}),
        "LR": (LogisticRegression(max_iter=1500, random_state=seed),
               {"clf__C": [0.01, 0.1, 1.0]}),
        "KNN": (KNeighborsClassifier(algorithm="kd_tree"),
                {"clf__n_neighbors": ks or [1], "clf__weights": ["uniform", "distance"]}),
        "SVM": (LinearSVC(dual=False, max_iter=5000, random_state=seed),
                {"clf__C": [0.001, 0.01, 0.1]}),
        "RF": (RandomForestClassifier(n_estimators=120, n_jobs=4, random_state=seed),
               {"clf__min_samples_leaf": [2, 12]}),
    }


def _tune(name, clf, grid, X, y, folds):
    pipeline = Pipeline([("prep", preprocessor(name)), ("clf", clf)])
    search = GridSearchCV(
        pipeline, grid, cv=folds, scoring=make_scorer(f1_score, zero_division=0),
        error_score="raise", n_jobs=1, refit=True,
    )
    start = perf_counter()
    search.fit(X, y)
    elapsed = perf_counter() - start
    details = pd.DataFrame(search.cv_results_)
    tuning = details[["rank_test_score", "mean_test_score", "std_test_score"]].copy()
    tuning.columns = ["rank", "cv_f1", "cv_sd"]
    tuning["params"] = details.params.map(json.dumps)
    tuning["selected"] = tuning.index == search.best_index_
    for i in range(len(folds)):
        tuning[f"fold_{i}_f1"] = details[f"split{i}_test_score"]
    result = {
        "cv_f1": search.best_score_, "best_params": json.dumps(search.best_params_),
        "train_s": elapsed, "refit_s": search.refit_time_,
    }
    return search.best_estimator_, result, tuning


def run(df, root=".", seed=42, n_boot=1000):
    """Fit 20 pipelines, persist models and CSVs, and return all result tables.

    Input must consist solely of matched observations, one row per survey.
    row_id is the positional index of this input. Keep Sample_ID for traceability.
    """
    validate_cohort(df)
    root = Path(root)
    models = root / "models"
    metrics = root / "outputs" / "metrics"
    models.mkdir(exist_ok=True, parents=True)
    metrics.mkdir(exist_ok=True, parents=True)
    train, test, folds, ledger = make_split(df, seed)
    y = df.target.to_numpy(dtype=int)
    identity = ledger.iloc[test].drop(columns=["partition", "fold"]).reset_index(drop=True)
    identity[FEATURES["D"]] = df.iloc[test][FEATURES["D"]].reset_index(drop=True)
    examples = df.iloc[train][FEATURES["D"]].dropna()
    examples.to_csv(models / "examples.csv", index=False)

    tables = defaultdict(list)
    scores = []
    smallest = min(len(t) for t, _ in folds)
    # Avoid nested BLAS thread pools. Tree training has its own small thread budget.
    with threadpool_limits(limits=1):
        for experiment, columns in FEATURES.items():
            X_train, X_test = df.iloc[train][columns], df.iloc[test][columns]
            for model, (clf, grid) in candidates(seed, smallest).items():
                fitted, search, tuning = _tune(experiment, clf, grid, X_train, y[train], folds)
                if model == "RF":
                    # Aggregate trees in a fixed order for reproducible tied test scores.
                    fitted["clf"].set_params(n_jobs=1)
                summary, results = evaluate(fitted, X_test, y[test], identity)
                results["tuning"] = tuning
                if model in ("LR", "RF"):
                    results["importance"] = explain(fitted, X_test, y[test], model, seed)
                joblib.dump(fitted, models / f"{experiment}_{model}.joblib", compress=3)
                scores.append({"experiment": experiment, "model": model, **summary, **search})
                for key, frame in results.items():
                    frame.insert(0, "model", model)
                    frame.insert(0, "experiment", experiment)
                    tables[key].append(frame)

    output = {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()}
    output["split"] = ledger
    output["scores"] = pd.DataFrame(scores)
    output["errors"] = error_profiles(output["predictions"])
    output["ablation"] = ablation(output["scores"], output["predictions"], n_boot, seed)
    for key, frame in output.items():
        frame.to_csv(metrics / f"{key}.csv", index=False)
    return output
