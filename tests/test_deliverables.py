"""Verify that a local execution produced reviewable, consistent artifacts."""
import importlib.util
from pathlib import Path
import unittest
import nbformat
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


class NotebookTest(unittest.TestCase):
    def test_executed_notebook(self):
        book = nbformat.read(ROOT / "REEF911.ipynb", as_version=4)
        nbformat.validate(book)
        cells = [cell for cell in book.cells if cell.cell_type == "code"]
        self.assertEqual([c.execution_count for c in cells], list(range(1,len(cells)+1)))
        records = [o for c in cells for o in c.outputs]
        self.assertFalse(any(o.output_type=="error" for o in records))
        self.assertEqual(sum("image/png" in o.get("data",{}) for o in records), 14)
        images = sorted((OUT / "figures").glob("*.png"))
        self.assertEqual(len(images),14)
        for image in images:
            with Image.open(image) as f:
                self.assertGreaterEqual(min(f.info["dpi"]), 299)
                f.verify()

    def test_all_class_reports(self):
        scores = pd.read_csv(OUT / "metrics/scores.csv")
        reports = pd.read_csv(OUT / "metrics/reports.csv")
        self.assertEqual(len(reports),80)
        for row in scores.itertuples():
            frame = reports[(reports.model==row.model) & (reports.experiment==row.experiment)]
            self.assertEqual(set(frame.label), {"0", "1", "macro avg", "weighted avg"})
            positive = frame[frame.label=="1"].iloc[0]
            self.assertEqual(positive.support, row.tp+row.fn)
            self.assertAlmostEqual(positive.f1,row.f1)
            self.assertAlmostEqual(positive.recall,row.recall)
            self.assertAlmostEqual(positive.precision,row.precision)

    @unittest.skipUnless(importlib.util.find_spec("streamlit") and importlib.util.find_spec("plotly")
                         and (ROOT / "models/A_LR.joblib").exists(),
                         "Install requirements-app.txt and execute the notebook to test the app")
    def test_streamlit(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        self.assertFalse(app.exception)
        pages = ["views/simulator.py", "views/intelligence.py", "views/laboratory.py", "views/science.py"]
        for page in pages:
            app.switch_page(page).run()
            self.assertFalse(app.exception, page)
            self.assertFalse(app.error, page)
            if page.endswith("simulator.py"):
                self.assertGreaterEqual(len(app.slider), 5)
                # Moving a slider re-scores the saved pipelines without errors.
                app.slider[3].set_value(app.slider[3].max).run()
                self.assertFalse(app.exception)

    @unittest.skipUnless(importlib.util.find_spec("streamlit") and (ROOT / "models/B_LR.joblib").exists(),
                         "Execute the notebook to create fitted pipelines")
    def test_app_explanations_are_exact(self):
        import joblib
        from reefui.explain import logit_terms, median_swap
        rows = pd.read_csv(ROOT / "models/examples.csv").dropna()
        row = rows.iloc[[len(rows) // 2]]
        lr = joblib.load(ROOT / "models/B_LR.joblib")
        intercept, terms = logit_terms(lr, row)
        self.assertAlmostEqual(intercept + terms.sum(), lr.decision_function(row[lr.feature_names_in_])[0], places=8)
        rf = joblib.load(ROOT / "models/B_RF.joblib")
        p, effects = median_swap(rf, row, rows.median())
        self.assertAlmostEqual(p, rf.predict_proba(row[rf.feature_names_in_])[0, 1])
        self.assertEqual(set(effects.index), set(rf.feature_names_in_))
