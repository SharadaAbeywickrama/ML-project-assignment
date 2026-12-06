import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import src.predict as predict_mod
from src.predict import (
    build_prediction_features,
    ensure_processed_data_available,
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

    def test_load_reference_data_retrieves_missing_csv_via_dvc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "food_price_processed.csv"
            dvc_path = Path(f"{csv_path}.dvc")
            dvc_path.write_text("outs:\n- path: food_price_processed.csv\n", encoding="utf-8")

            sample_df = self.ref_df.head(2).copy()

            def fake_subprocess_run(cmd, **kwargs):
                class Res:
                    returncode = 0
                    stdout = ""
                    stderr = ""

                if "pull" in cmd:
                    sample_df.to_csv(csv_path, index=False)
                return Res()

            with patch.dict("os.environ", {"DAGSHUB_USER": "u", "DAGSHUB_TOKEN": "tok"}, clear=False):
                with patch("src.predict.subprocess.run", side_effect=fake_subprocess_run) as mock_run:
                    loaded = load_reference_data(csv_path)
                    self.assertEqual(len(loaded), 2)
                    commands = [" ".join(call.args[0]) for call in mock_run.call_args_list]
                    self.assertTrue(any("remote modify --local origin user u" in c for c in commands))
                    self.assertTrue(any("dvc pull" in c for c in commands))

    def test_ensure_processed_data_raises_clear_error_on_dvc_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "food_price_processed.csv"
            Path(f"{csv_path}.dvc").write_text("outs:\n- path: food_price_processed.csv\n", encoding="utf-8")

            class FailRes:
                returncode = 1
                stdout = ""
                stderr = "401 Unauthorized"

            with patch.dict("os.environ", {"DAGSHUB_USER": "", "DAGSHUB_TOKEN": ""}, clear=False):
                with patch("src.predict.subprocess.run", return_value=FailRes()):
                    with self.assertRaises(RuntimeError) as ctx:
                        ensure_processed_data_available(csv_path)
                    self.assertIn("DAGSHUB_USER", str(ctx.exception))

    def test_ensure_processed_data_uses_app_data_fallback_when_dvc_copy_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_dvc_copy = Path(tmpdir) / "food_price_processed.csv"
            with patch.object(predict_mod, "DEFAULT_DATA_PATH", missing_dvc_copy):
                with patch("src.predict.subprocess.run") as mock_run:
                    resolved = ensure_processed_data_available(missing_dvc_copy)
                    self.assertEqual(resolved, predict_mod.FALLBACK_DATA_PATH)
                    self.assertTrue(resolved.exists())
                    mock_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
