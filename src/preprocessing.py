"""Predictor allow-lists, fold-local transformations and site-level splitting."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


THERMAL = ["Temperature_Kelvin", "SSTA", "TSA", "SSTA_DHW", "TSA_DHW"]
ENVIRONMENTAL = THERMAL + ["Depth_m", "Turbidity"]
FEATURES = {
    "A": THERMAL,
    "B": THERMAL + ["chlor_a"],
    "C": ENVIRONMENTAL,
    "D": ENVIRONMENTAL + ["chlor_a"],
}
LOG_FEATURES = ["SSTA_DHW", "TSA_DHW", "Depth_m", "Turbidity", "chlor_a"]


def preprocessor(experiment):
    """Keep the sign of anomalies and compress right tails of positive variables."""
    cols = FEATURES[experiment]
    linear = [x for x in cols if x not in LOG_FEATURES]
    skew = [x for x in cols if x in LOG_FEATURES]
    # An empty training fold column stays constant at zero instead of changing width.
    direct = SimpleImputer(strategy="median", keep_empty_features=True)
    logged = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ])
    transform = ColumnTransformer(
        [("linear", direct, linear), ("skew", logged, skew)],
        remainder="drop", verbose_feature_names_out=False,
    )
    return Pipeline([("columns", transform), ("scale", StandardScaler())])


def validate_cohort(df):
    """Fail before training if rows cannot take part in all four experiments."""
    if df["target"].isna().any() or set(df["target"]) != {0, 1}:
        raise ValueError("Both target classes (0 and 1) are required.")
    if "Percent_Bleaching" in df:
        pct = pd.to_numeric(df["Percent_Bleaching"], errors="coerce")
        if not pct.between(0, 100).fillna(False).all() or (pct.gt(0) != df.target).any():
            raise ValueError("Unexpected bleaching label or invalid percentage.")
    if df.Site_ID.isna().any() or df.Sample_ID.isna().any():
        raise ValueError("Identifiers are required for split and prediction audits.")
    if df.duplicated(["Site_ID", "Sample_ID"]).any():
        raise ValueError("Resolve duplicate survey keys before splitting.")
    if df.chlor_a.isna().any() or (df.chlor_a <= 0).any():
        raise ValueError("Use the common cohort of positive, valid satellite matches.")
    if np.isinf(df[FEATURES["D"]].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Clean infinite feature values before training.")
    if (df[LOG_FEATURES] < 0).any().any():
        raise ValueError("Negative values in nonnegative predictor columns.")


def site_groups(df):
    """Keep a site and any other IDs sharing its exact coordinates together."""
    coords = ["Latitude_Degrees", "Longitude_Degrees"]
    if not set(coords).issubset(df):
        return df.Site_ID.to_numpy()
    if df[coords].isna().any().any():
        raise ValueError("A matched reef must have valid coordinates.")
    if df.groupby("Site_ID")[coords].nunique().gt(1).any().any():
        raise ValueError("Resolve Site_IDs with inconsistent coordinates first.")
    return df.groupby(coords)["Site_ID"].transform("min").to_numpy()


def make_split(df, seed=42):
    """Return positional indices, reusable training folds and an assignment ledger."""
    y = df.target.to_numpy(dtype=int)
    groups = site_groups(df)
    # Use the first feasible random split. Never compare model performance across splits.
    splitter = GroupShuffleSplit(n_splits=25, test_size=0.2, random_state=seed)
    for train, test in splitter.split(df, y, groups):
        if len(np.unique(y[train])) == len(np.unique(y[test])) == 2:
            break
    else:
        raise ValueError("Could not create a two-class, site-disjoint holdout.")
    if set(groups[train]) & set(groups[test]):
        raise RuntimeError("Site leakage in holdout.")

    # Fold indices are relative to the outer training partition, as expected by GridSearchCV.
    for n_splits in (3, 2):
        if len(np.unique(groups[train])) < n_splits:
            continue
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(cv.split(train, y[train], groups[train]))
        if all(len(np.unique(y[train[idx]])) == 2 for pair in folds for idx in pair):
            break
    else:
        raise ValueError("Too few independent sites with both classes for grouped tuning.")
    ledger = df[["Site_ID", "Sample_ID", "target"]].reset_index(drop=True).copy()
    ledger.insert(0, "row_id", np.arange(len(df)))
    ledger["site_group"] = groups
    ledger["partition"] = "test"
    ledger["fold"] = -1
    for i, (inner, valid) in enumerate(folds):
        if set(groups[train[inner]]) & set(groups[train[valid]]):
            raise RuntimeError("Site leakage in tuning.")
        ledger.loc[train[valid], ["partition", "fold"]] = ["train", i]
    return train, test, folds, ledger
