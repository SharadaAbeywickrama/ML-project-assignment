import unittest

import pandas as pd

from src.data_validation import (
    DataValidationError,
    validate_food_price_data,
    validate_processed_data,
    validate_raw_data,
)


def _make_valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "market_name": "Colombo City",
                "commodity_name": "Rice (white)",
                "commodity_category": "cereals and tubers",
                "price": 244.95,
                "unit": "KG",
                "price_type": "Retail",
                "date": "2025-07-15",
                "target_next_month_price": 246.50,
            },
            {
                "market_name": "Kandy",
                "commodity_name": "Beans",
                "commodity_category": "vegetables and fruits",
                "price": 510.00,
                "unit": "KG",
                "price_type": "Retail",
                "date": "2025-07-15",
                "target_next_month_price": 495.00,
            },
        ]
    )


class TestDataValidation(unittest.TestCase):
    def test_valid_dataset_passes_without_modification(self) -> None:
        df = _make_valid_df()
        validated = validate_food_price_data(df)
        pd.testing.assert_frame_equal(validated, df)

    def test_missing_required_column_fails(self) -> None:
        df = _make_valid_df().drop(columns=["commodity_category"])
        with self.assertRaises(DataValidationError) as ctx:
            validate_food_price_data(df)
        self.assertIn("commodity_category", str(ctx.exception))

    def test_null_values_fail(self) -> None:
        df = _make_valid_df()
        df.loc[0, "market_name"] = None
        with self.assertRaises(DataValidationError) as ctx:
            validate_food_price_data(df)
        self.assertIn("market_name", str(ctx.exception))

    def test_empty_market_or_commodity_name_fails(self) -> None:
        df = _make_valid_df()
        df.loc[1, "commodity_name"] = "   "
        with self.assertRaises(DataValidationError) as ctx:
            validate_food_price_data(df)
        self.assertIn("commodity_name", str(ctx.exception))

    def test_negative_prices_fail(self) -> None:
        df = _make_valid_df()
        df.loc[0, "price"] = -15.0
        with self.assertRaises(DataValidationError) as ctx:
            validate_food_price_data(df)
        self.assertIn("price", str(ctx.exception))

        df_target = _make_valid_df()
        df_target.loc[1, "target_next_month_price"] = -1.0
        with self.assertRaises(DataValidationError) as ctx_target:
            validate_food_price_data(df_target)
        self.assertIn("target_next_month_price", str(ctx_target.exception))

    def test_invalid_dates_fail(self) -> None:
        df = _make_valid_df()
        df.loc[0, "date"] = "not-a-valid-date"
        with self.assertRaises(DataValidationError) as ctx:
            validate_food_price_data(df)
        self.assertIn("date", str(ctx.exception))

    def test_duplicate_records_fail(self) -> None:
        df = _make_valid_df()
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(DataValidationError) as ctx:
            validate_food_price_data(df)
        self.assertIn("Duplicate records", str(ctx.exception))

    def test_actual_raw_and_processed_datasets_pass_validation(self) -> None:
        raw_df = pd.read_csv("data/raw/hdx_hapi_food_price_lka.csv", low_memory=False)
        validate_raw_data(raw_df)

        proc_df = pd.read_csv("data/processed/food_price_processed.csv")
        validate_processed_data(proc_df)


if __name__ == "__main__":
    unittest.main()
