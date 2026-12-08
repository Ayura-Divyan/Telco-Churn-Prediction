import tempfile
import unittest
from pathlib import Path

import pandas as pd

from churn_prediction import evaluate_models, load_dataset


class ChurnPredictionTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "customerID": [f"customer-{i}" for i in range(40)],
                "tenure": list(range(40)),
                "MonthlyCharges": [30 + i for i in range(40)],
                "TotalCharges": [" " if i == 0 else str(30 + i) for i in range(40)],
                "Contract": ["Month-to-month" if i % 2 else "One year" for i in range(40)],
                "Churn": ["Yes" if i % 2 else "No" for i in range(40)],
            }
        )

    def test_load_dataset_cleans_total_charges_and_excludes_customer_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telco.csv"
            self.data.to_csv(path, index=False)
            features, targets = load_dataset(path)

        self.assertNotIn("customerID", features.columns)
        self.assertTrue(pd.isna(features.loc[0, "TotalCharges"]))
        self.assertEqual(targets.tolist(), [i % 2 for i in range(40)])

    def test_evaluate_models_returns_metrics_for_each_classifier(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telco.csv"
            self.data.to_csv(path, index=False)
            features, targets = load_dataset(path)

        results = evaluate_models(features, targets)

        self.assertEqual(set(results), {"KNN", "Logistic Regression", "Random Forest"})
        self.assertTrue(
            all(
                set(scores) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
                and all(0 <= score <= 1 for score in scores.values())
                for scores in results.values()
            )
        )

    def test_load_dataset_rejects_non_yes_no_churn(self):
        self.data.loc[0, "Churn"] = "unknown"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telco.csv"
            self.data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "only Yes/No"):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
