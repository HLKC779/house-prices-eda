import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.house_prices import (
    data_quality_summary,
    listing_features,
    make_preprocessor,
    regression_metrics,
    rmsle,
    validate_training_data,
)


class HousePricesTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "Id": [1, 2, 3, 4],
                "GrLivArea": [1200, 1500, 1000, 1800],
                "OverallQual": [5, 7, 4, 8],
                "Neighborhood": ["A", "B", "A", None],
                "YrSold": [2008, 2009, 2010, 2010],
                "SalePrice": [150000, 220000, 125000, 280000],
            }
        )

    def test_listing_features_exclude_identifiers_target_and_sale_outcomes(self):
        features = listing_features(self.data)
        self.assertEqual(
            list(features.columns), ["GrLivArea", "OverallQual", "Neighborhood"]
        )

    def test_summary_exposes_missingness_and_transaction_columns(self):
        summary = data_quality_summary(self.data)
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(summary["missing_by_column"]["Neighborhood"], 1)
        self.assertEqual(summary["excluded_columns_present"], ["Id", "YrSold"])

    def test_training_data_validation_rejects_nonpositive_and_missing_target(self):
        bad_prices = self.data.copy()
        bad_prices.loc[0, "SalePrice"] = 0
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            validate_training_data(bad_prices)

        missing_target = self.data.drop(columns="SalePrice")
        with self.assertRaisesRegex(ValueError, "SalePrice"):
            validate_training_data(missing_target)

    def test_rmsle_clips_negative_predictions(self):
        self.assertAlmostEqual(rmsle([100, 200], [-10, 200]), np.sqrt(np.log1p(100) ** 2 / 2))

    def test_metrics_and_preprocessing_pipeline_fit_mixed_data(self):
        scores = regression_metrics([100, 200], [110, 180])
        self.assertGreater(scores["rmsle"], 0)
        self.assertGreater(scores["rmse_dollars"], 0)
        self.assertGreater(scores["mae_dollars"], 0)

        x = listing_features(self.data)
        model = Pipeline(
            [("preprocess", make_preprocessor()), ("model", Ridge())]
        )
        model.fit(x, self.data["SalePrice"])
        self.assertEqual(model.predict(x).shape, (len(x),))


if __name__ == "__main__":
    unittest.main()
