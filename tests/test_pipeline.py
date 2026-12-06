import unittest

import numpy as np

from src.predict import (
    build_prediction_features,
    load_model_bundle,
    load_reference_data,
    predict_next_month_price,
)


class TestPredictionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle()
        cls.ref_df = load_reference_data()

    def test_feature_builder_matches_processed_schema(self) -> None:
        sample = self.ref_df.iloc[-1]
        market_meta = {
            "admin1_name": sample["admin1_name"],
            "admin2_name": sample["admin2_name"],
            "market_name": sample["market_name"],
            "lat": sample["lat"],
            "lon": sample["lon"],
        }
        commodity_meta = {
            "commodity_category": sample["commodity_category"],
            "commodity_name": sample["commodity_name"],
            "unit": sample["unit"],
        }

        input_df = build_prediction_features(
            market_meta=market_meta,
            commodity_meta=commodity_meta,
            year=int(sample["year"]),
            month=int(sample["month"]),
            current_price=float(sample["current_price"]),
            lag_1m=float(sample["lag_1m"]),
            lag_2m=float(sample["lag_2m"]),
            lag_3m=float(sample["lag_3m"]),
            bundle=self.bundle,
        )

        self.assertEqual(list(input_df.columns), self.bundle["features"])
        self.assertEqual(len(input_df.columns), 21)
        for num_col in self.bundle["numeric_features"]:
            self.assertAlmostEqual(
                float(input_df[num_col].iloc[0]),
                float(sample[num_col]),
                places=6,
                msg=f"Mismatch on {num_col}",
            )

    def test_price_reconstruction_and_shap_additivity(self) -> None:
        sample = self.ref_df.iloc[-1]
        input_df = build_prediction_features(
            market_meta={
                "admin1_name": sample["admin1_name"],
                "admin2_name": sample["admin2_name"],
                "market_name": sample["market_name"],
                "lat": sample["lat"],
                "lon": sample["lon"],
            },
            commodity_meta={
                "commodity_category": sample["commodity_category"],
                "commodity_name": sample["commodity_name"],
                "unit": sample["unit"],
            },
            year=int(sample["year"]),
            month=int(sample["month"]),
            current_price=float(sample["current_price"]),
            lag_1m=float(sample["lag_1m"]),
            lag_2m=float(sample["lag_2m"]),
            lag_3m=float(sample["lag_3m"]),
            bundle=self.bundle,
        )

        result = predict_next_month_price(input_df, self.bundle)
        expected_price = max(0.0, result["current_price"] + result["predicted_delta"])
        self.assertAlmostEqual(result["predicted_price"], expected_price, places=6)

        shap_sum = float(np.sum(result["contributions"]["shap_value"]))
        self.assertEqual(len(result["contributions"]), 21)
        self.assertIn(f"LKR/{sample['unit']}", result["summary_text"])
        self.assertAlmostEqual(
            result["base_value"] + shap_sum,
            result["predicted_delta"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
