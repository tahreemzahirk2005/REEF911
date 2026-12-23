"""Input validation and sample definition. Paths are relative to the project root."""
from pathlib import Path
import pandas as pd
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "outputs/reports"
KEY = ["Site_ID", "Sample_ID"]
PREDICTORS = ["Temperature_Kelvin", "SSTA", "TSA", "SSTA_DHW", "TSA_DHW", "Depth_m", "Turbidity"]


def prior_month(dates):
    return (pd.to_datetime(dates).dt.to_period("M") - 1).astype(str)


def canonical_lon(lon):
    return (lon + 180) % 360 - 180


def load_reefs(path=None):
    path = ROOT / (path or CONFIG["coral_csv"])
    df = pd.read_csv(path, na_values=["nd"], low_memory=False)
    df["source_row"] = np.arange(len(df)) + 2
    df["Date"] = pd.to_datetime(df.Date, errors="coerce", format="%Y-%m-%d")
    for name in [*PREDICTORS, "Percent_Bleaching", "Latitude_Degrees", "Longitude_Degrees"]:
        df[name] = pd.to_numeric(df[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["target"] = (df.Percent_Bleaching > 0).astype("Int64").where(df.Percent_Bleaching.between(0,100))
    return df


def eligible_samples(df, times):
    """Retain one row per survey. Never collapse distinct sites, dates or outcomes."""
    work = df.copy()
    work["sat_month"] = prior_month(work.Date)
    work["reason"] = np.select([
        work.target.isna(), work.Date.isna(), ~work.sat_month.isin(times),
        ~work.Latitude_Degrees.between(-90,90) | ~work.Longitude_Degrees.between(-180,360),
        work[KEY].isna().any(axis=1)
    ], ["missing or invalid target", "invalid date", "outside preceding-month coverage",
        "invalid coordinates", "missing ID"], default="eligible")
    rows = work.loc[work.reason.eq("eligible")].copy()
    rows["Longitude_Degrees"] = canonical_lon(rows.Longitude_Degrees)
    check = ["Date", "Latitude_Degrees", "Longitude_Degrees", "target", *PREDICTORS]
    if rows.groupby(KEY)[check].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Ambiguous site/sample combination. Inspect repeated surveys.")
    repeat = rows.duplicated(KEY)
    work.loc[rows.index[repeat], "reason"] = "repeated sample"
    samples = rows[~repeat].drop(columns="reason").copy()
    samples["target"] = samples.target.astype(int)
    audit = work[["source_row", *KEY, "reason", "sat_month"]]
    return samples.reset_index(drop=True), audit
