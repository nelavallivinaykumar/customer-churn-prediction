"""Regression checks for packaged assets, form inputs and prediction results."""

import itertools
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


class ChurnAppTests(unittest.TestCase):
    def test_app_and_predictions(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.tabs), 3)
        self.assertEqual(len(app.dataframe), 2)
        self.assertEqual(len(app.dataframe[0].value), 8)
        self.assertEqual(len(app.dataframe[1].value), 20)

        # Exercise both outcomes with the bundled model.
        for tenure, calls, monthly, total, contract, internet, support, payment, expected in [
            (68, 0, 29.0, 1800.0, "Two year", "No", "Yes", "Bank transfer", "No"),
            (2, 10, 150.0, 300.0, "Month-to-month", "Fiber optic", "No", "Electronic check", "Yes"),
        ]:
            app.slider[1].set_value(tenure)
            app.slider[2].set_value(calls)
            app.number_input[0].set_value(monthly)
            app.number_input[1].set_value(total)
            app.selectbox[0].select(contract)
            app.selectbox[1].select(internet)
            app.selectbox[2].select(payment)
            app.radio[0].set_value(support)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            metrics = {m.label: m.value for m in app.metric}
            self.assertEqual(metrics["Prediction"], expected)
            percent = float(metrics["Churn Probability"].rstrip("%"))
            self.assertTrue(0 <= percent <= 100)
            self.assertEqual(percent >= 50, expected == "Yes")

    def test_all_category_combinations(self):
        with (ROOT / "churn_model.pkl").open("rb") as file:
            model = pickle.load(file)["model"]
        rows = pd.DataFrame(
            itertools.product(
                ["Month-to-month", "One year", "Two year"],
                ["DSL", "Fiber optic", "No"],
                ["Yes", "No"],
                ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
            ),
            columns=["ContractType", "InternetService", "TechSupport", "PaymentMethod"],
        )
        rows = rows.assign(Age=35, Tenure_Months=12, MonthlyCharges=70.0,
                           TotalCharges=800.0, NumSupportCalls=2)
        proba = model.predict_proba(rows)
        self.assertEqual(proba.shape, (72, 2))
        self.assertTrue(np.all((proba >= 0) & (proba <= 1)))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_missing_files(self):
        # Use a separate folder so these tests never modify project files.
        with tempfile.TemporaryDirectory() as folder:
            script = shutil.copy(ROOT / "app.py", folder)
            app = AppTest.from_file(script, default_timeout=45).run()
            self.assertFalse(app.exception)
            self.assertIn("Missing churn_model.pkl", app.error[0].value)
            shutil.copy(ROOT / "churn_model.pkl", folder)
            app.run()
            self.assertIn("customer_churn_dataset.csv", app.warning[0].value)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("Churn Probability", [m.label for m in app.metric])


if __name__ == "__main__":
    unittest.main()
