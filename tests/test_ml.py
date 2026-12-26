"""Offline checks with the original reef file and, when available, notebook outputs."""
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline

from src.data_loading import CONFIG, load_reefs
from src.evaluation import PAIRED_METRICS, _resampled_metrics
from src.preprocessing import FEATURES, make_split, preprocessor, validate_cohort


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"


class FeatureTest(unittest.TestCase):
    def test_allowlist_and_pairs(self):
        self.assertEqual(FEATURES["A"], [
            "Temperature_Kelvin", "SSTA", "TSA", "SSTA_DHW", "TSA_DHW"
        ])
        self.assertEqual(FEATURES["C"], FEATURES["A"] + ["Depth_m", "Turbidity"])
        for before, after in [("A", "B"), ("C", "D")]:
            self.assertEqual(FEATURES[after], FEATURES[before] + ["chlor_a"])


@unittest.skipUnless((ROOT / CONFIG["coral_csv"]).exists(), "Local survey CSV required")
class SurveyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = load_reefs()
        cls.df = data.loc[data.target.notna() & data.Date.ge("2002-08-01")].drop_duplicates(
            ["Site_ID", "Sample_ID"]
        ).reset_index(drop=True)
        cls.train, cls.test, cls.folds, cls.ledger = make_split(cls.df)

    def test_disjoint_folds(self):
        sites = self.df.Site_ID.to_numpy()
        group = self.ledger.site_group.to_numpy()
        for ids in (sites, group):
            self.assertFalse(set(ids[self.train]) & set(ids[self.test]))
            for train, valid in self.folds:
                self.assertFalse(set(ids[self.train[train]]) & set(ids[self.train[valid]]))
        for idx in (self.train, self.test):
            self.assertEqual(set(self.df.target.iloc[idx]), {0, 1})
        self.assertTrue((self.ledger.groupby("Site_ID").fold.nunique() == 1).all())

    def test_imputation_and_scaling_fit_on_training_only(self):
        prep = preprocessor("C")
        train = self.df.iloc[self.train]
        X = prep.fit_transform(train)
        self.assertEqual(list(prep.get_feature_names_out()), FEATURES["C"])
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-10)
        statistics = prep["columns"].named_transformers_["skew"]["impute"].statistics_
        np.testing.assert_allclose(statistics, train[FEATURES["C"][3:]].median())
        self.assertTrue(np.isfinite(prep.transform(self.df.iloc[self.test])).all())

    def test_cluster_weights_equal_copying_observed_rows(self):
        # Real thermal data supply tied scores at repeated visits.
        X, y = self.df[FEATURES["A"]], self.df.target.to_numpy(dtype=int)
        model = Pipeline([("prep", preprocessor("A")), ("clf", LogisticRegression())])
        model.fit(X.iloc[self.train], y[self.train])
        pred = model.predict(X.iloc[self.test])
        score = model.predict_proba(X.iloc[self.test])[:, 1]
        y = y[self.test]
        groups, ids = np.unique(self.ledger.site_group.to_numpy()[self.test], return_inverse=True)
        sample = np.random.default_rng(123).integers(0, len(groups), len(groups))
        weights = np.bincount(sample, minlength=len(groups))[ids]
        actual = _resampled_metrics(y, pred, score, weights[None, :])[0]
        idx = np.repeat(np.arange(len(y)), weights)
        truth, calls = y[idx], pred[idx]
        expected = [f1_score(truth, calls), recall_score(truth, calls),
                    roc_auc_score(truth, score[idx]), precision_score(truth, calls),
                    1 - recall_score(truth, calls)]
        np.testing.assert_allclose(actual, expected)


@unittest.skipUnless((METRICS / "scores.csv").exists() and (METRICS / "predictions.csv").exists()
                     and (ROOT / "data" / "processed" / "integrated.csv").exists(),
                     "Run the notebook first to create local prediction and integrated data files")
class ArtifactTest(unittest.TestCase):
    def test_saved_pipelines_and_metrics(self):
        df = pd.read_csv(ROOT / "data" / "processed" / "integrated.csv", low_memory=False,
                         float_precision="round_trip")
        validate_cohort(df)
        split = pd.read_csv(METRICS / "split.csv")
        self.assertEqual(len(split), len(df))
        self.assertTrue(split.groupby("Site_ID").fold.nunique().eq(1).all())
        self.assertTrue(split.groupby("site_group").partition.nunique().eq(1).all())
        holdout = split.loc[split.partition == "test", "row_id"].to_numpy()
        scores = pd.read_csv(METRICS / "scores.csv").set_index(["experiment", "model"])
        predictions = pd.read_csv(METRICS / "predictions.csv", float_precision="round_trip")
        roc = pd.read_csv(METRICS / "roc.csv").groupby(["experiment", "model"])
        pr = pd.read_csv(METRICS / "pr.csv").groupby(["experiment", "model"])
        tuning = pd.read_csv(METRICS / "tuning.csv").groupby(["experiment", "model"])
        self.assertEqual(len(scores), 20)
        self.assertEqual(len(predictions), len(holdout) * 20)
        for (experiment, model), row in scores.iterrows():
            with self.subTest(experiment=experiment, model=model):
                pred = predictions[(predictions.experiment == experiment) & (predictions.model == model)]
                np.testing.assert_array_equal(pred.row_id.to_numpy(), holdout)
                sample = df.iloc[holdout]
                np.testing.assert_array_equal(pred.target, sample.target)
                np.testing.assert_array_equal(pred.Site_ID, sample.Site_ID)
                pipeline = joblib.load(ROOT / "models" / f"{experiment}_{model}.joblib")
                self.assertEqual(list(pipeline.feature_names_in_), FEATURES[experiment])
                # Reload and predict on a fixed slice, then recompute all metrics on all records.
                X = sample.iloc[:50][FEATURES[experiment]]
                np.testing.assert_array_equal(pipeline.predict(X), pred.prediction.iloc[:50])
                values = (pipeline.predict_proba(X)[:, 1] if hasattr(pipeline, "predict_proba")
                          else pipeline.decision_function(X))
                np.testing.assert_allclose(values, pred.score.iloc[:50], atol=1e-12)
                y, calls = pred.target, pred.prediction
                tn, fp, fn, tp = confusion_matrix(y, calls, labels=[0, 1]).ravel()
                self.assertEqual([tn, fp, fn, tp], [row.tn, row.fp, row.fn, row.tp])
                actual = {
                    "accuracy": accuracy_score(y, calls),
                    "balanced_accuracy": balanced_accuracy_score(y, calls),
                    "precision": precision_score(y, calls, zero_division=0),
                    "recall": recall_score(y, calls),
                    "f1": f1_score(y, calls),
                    "roc_auc": roc_auc_score(y, pred.score),
                    "average_precision": average_precision_score(y, pred.score),
                    "specificity": tn / (tn + fp), "fnr": fn / (tp + fn),
                }
                for metric, value in actual.items():
                    self.assertAlmostEqual(row[metric], value)
                key = (experiment, model)
                fpr, tpr, _ = roc_curve(y, pred.score)
                precision, recall, _ = precision_recall_curve(y, pred.score)
                np.testing.assert_allclose(roc.get_group(key).fpr, fpr)
                np.testing.assert_allclose(roc.get_group(key).tpr, tpr)
                np.testing.assert_allclose(pr.get_group(key).precision, precision)
                np.testing.assert_allclose(pr.get_group(key).recall, recall)
                grid = tuning.get_group(key)
                self.assertEqual(int(grid.selected.sum()), 1)
                self.assertAlmostEqual(row.cv_f1, grid.cv_f1.max())
                self.assertEqual(row.best_params, grid.loc[grid.selected, "params"].item())
        for row in pd.read_csv(METRICS / "ablation.csv").itertuples():
            self.assertIn(row.metric, PAIRED_METRICS)
            after, before = row.comparison.split("-")
            expected = scores.loc[(after, row.model), row.metric] - scores.loc[(before, row.model), row.metric]
            self.assertAlmostEqual(row.delta, expected)
