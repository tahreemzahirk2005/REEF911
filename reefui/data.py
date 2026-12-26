"""Cached, read-only access to the artifacts that REEF911.ipynb writes.

Nothing here trains a model or invents a value. Every loader reads a file produced
by the notebook pipeline; when a file is missing the caller shows an empty state.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
METRICS = ROOT / "outputs" / "metrics"
REPORTS = ROOT / "outputs" / "reports"
PROCESSED = ROOT / "data" / "processed"

# name: (short label, long label, unit)
FEATURES = {
    "Temperature_Kelvin": ("SST", "Sea surface temperature", "K"),
    "SSTA": ("SSTA", "SST anomaly", "°C"),
    "TSA": ("TSA", "Thermal stress anomaly", "°C"),
    "SSTA_DHW": ("SSTA DHW", "Accumulated SST anomaly", "°C·weeks"),
    "TSA_DHW": ("TSA DHW", "Degree heating weeks (TSA)", "°C·weeks"),
    "Depth_m": ("Depth", "Survey depth", "m"),
    "Turbidity": ("Turbidity", "Turbidity (source index)", "index"),
    "chlor_a": ("Chl-a", "Preceding-month chlorophyll-a", "mg/m³"),
}
EXPERIMENTS = {
    "A": "Thermal",
    "B": "Thermal + chlorophyll-a",
    "C": "Thermal + habitat",
    "D": "Thermal + habitat + chlorophyll-a",
}
PAIRS = {"A": "B", "C": "D"}
ALGORITHMS = {"Dummy": "Dummy baseline", "LR": "Logistic regression", "KNN": "K-nearest neighbours",
              "SVM": "Linear SVM", "RF": "Random forest"}
METRICS_LABELS = {"f1": "F1", "recall": "Recall", "precision": "Precision", "roc_auc": "ROC-AUC",
                  "average_precision": "Average precision", "balanced_accuracy": "Balanced accuracy",
                  "specificity": "Specificity", "accuracy": "Accuracy", "fnr": "False-negative rate"}


def label(feature, unit=True):
    short, long, u = FEATURES[feature]
    return f"{long} ({u})" if unit else long


class Missing(Exception):
    """A notebook artifact has not been generated on this machine."""


def _shown(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _csv(path, **kw):
    if not path.exists():
        raise Missing(_shown(path))
    return pd.read_csv(path, **kw)


# Metrics ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def scores():
    return _csv(METRICS / "scores.csv")


@st.cache_data(show_spinner=False)
def ablation():
    return _csv(METRICS / "ablation.csv")


@st.cache_data(show_spinner=False)
def importance():
    return _csv(METRICS / "importance.csv")


@st.cache_data(show_spinner=False)
def errors():
    return _csv(METRICS / "errors.csv")


@st.cache_data(show_spinner=False)
def tuning():
    return _csv(METRICS / "tuning.csv")


def _thin(frame, x, y, keep=420):
    """Keep curve shape while sending fewer vertices to the browser."""
    out = []
    for key, g in frame.groupby(["experiment", "model"], sort=False):
        if len(g) > keep:
            idx = np.unique(np.r_[np.linspace(0, len(g) - 1, keep).astype(int), len(g) - 1])
            g = g.iloc[idx]
        out.append(g)
    return pd.concat(out, ignore_index=True)


@st.cache_data(show_spinner=False)
def roc():
    return _thin(_csv(METRICS / "roc.csv"), "fpr", "tpr")


@st.cache_data(show_spinner=False)
def pr():
    return _thin(_csv(METRICS / "pr.csv"), "recall", "precision")


@st.cache_resource(show_spinner=False)
def predictions():
    """Held-out predictions (gitignored, present after a local notebook run)."""
    return _csv(METRICS / "predictions.csv")


@st.cache_resource(show_spinner=False)
def split():
    return _csv(METRICS / "split.csv")


@st.cache_data(show_spinner=False)
def integration():
    return _csv(REPORTS / "integration.csv").set_index("measure")["value"]


# Observations --------------------------------------------------------------------------
COLUMNS = ["Site_ID", "Sample_ID", "Data_Source", "Latitude_Degrees", "Longitude_Degrees", "Ocean_Name",
           "Realm_Name", "Ecoregion_Name", "Country_Name", "Site_Name", "Date", "Percent_Bleaching",
           "target", "sat_month", "sat_time", "distance_km", "rank", "status", "cell_lat", "cell_lon",
           *FEATURES]


@st.cache_resource(show_spinner="Reading reef surveys…")
def surveys():
    """Eligible surveys (one row per site and sample) with their satellite match status."""
    df = _csv(PROCESSED / "eligible.csv", usecols=COLUMNS, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])
    df["date_label"] = df["Date"].dt.strftime("%b %Y")
    df["date_long"] = df["Date"].dt.strftime("%d %b %Y")
    df["year"] = df["Date"].dt.year
    df["sat_period"] = pd.to_datetime(df["sat_month"] + "-01")
    df["sat_mon"] = df["sat_period"].dt.month
    df["hemisphere"] = np.where(df["Latitude_Degrees"] >= 0, "Northern", "Southern")
    df["outcome"] = np.where(df["target"] == 1, "Bleached", "No bleaching")
    df["matched"] = df["status"].eq("matched")
    for c in ("Ocean_Name", "Realm_Name", "Country_Name", "Site_Name", "Ecoregion_Name"):
        df[c] = df[c].fillna("Unrecorded")
    return df


@st.cache_resource(show_spinner=False)
def sites(_df, key):
    """One point per reef coordinate for maps (keyed by the filter selection)."""
    df = _df
    g = df.groupby(["Latitude_Degrees", "Longitude_Degrees"], sort=False)
    out = g.agg(surveys=("target", "size"), bleached=("target", "sum"),
                mean_pct=("Percent_Bleaching", "mean"), first=("year", "min"), last=("year", "max"),
                country=("Country_Name", "first"), site=("Site_Name", "first"),
                ocean=("Ocean_Name", "first"), matched=("matched", "mean"),
                chl=("chlor_a", "median"), dhw=("TSA_DHW", "median")).reset_index()
    out["share"] = out["bleached"] / out["surveys"]
    return out


# Models ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading fitted pipeline…")
def model(experiment, algorithm):
    path = MODELS / f"{experiment}_{algorithm}.joblib"
    if not path.exists():
        raise Missing(_shown(path))
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def training_rows():
    """Complete training-partition rows saved by src.training.run (never test rows)."""
    return _csv(MODELS / "examples.csv").dropna().reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def training_median():
    """Typical training survey, shared by every simulator explanation."""
    return training_rows().median()


@st.cache_resource(show_spinner=False)
def model_predictions(experiment, algorithm):
    """Shared held-out prediction slice for one fitted model (read-only)."""
    pred = predictions()
    return pred[(pred.experiment == experiment) & (pred.model == algorithm)].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def scenario_rows():
    """Complete held-out test surveys (never used for fitting) with their recorded outcome.

    Falls back to training rows if the gitignored predictions file is absent.
    Returns (frame, source) where source is "held-out" or "training".
    """
    try:
        pred = predictions()
    except Missing:
        return training_rows().assign(target=np.nan), "training"
    cols = ["row_id", "Site_ID", "target", *FEATURES]
    rows = pred[(pred.experiment == "A") & (pred.model == "Dummy")][cols].dropna().reset_index(drop=True)
    return rows, "held-out"


# Statistics --------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
