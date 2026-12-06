import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "lightgbm_food_price_model.pkl"
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "food_price_processed.csv"
FALLBACK_DATA_PATH = ROOT / "app_data" / "food_price_processed.csv"

FEATURE_LABELS = {
    "admin1_name": "Province",
    "admin2_name": "District",
    "market_name": "Market",
    "commodity_category": "Category",
    "commodity_name": "Commodity",
    "unit": "Unit",
    "year": "Year",
    "month": "Month",
    "quarter": "Quarter",
    "month_sin": "Seasonal cycle (sin)",
    "month_cos": "Seasonal cycle (cos)",
    "lat": "Latitude",
    "lon": "Longitude",
    "current_price": "Current price (t)",
    "lag_1m": "Price 1 month ago",
    "lag_2m": "Price 2 months ago",
    "lag_3m": "Price 3 months ago",
    "rolling_mean_3m": "3-month average price",
    "rolling_std_3m": "3-month price volatility",
    "price_diff_1m": "1-month price change",
    "pct_change_1m": "1-month % change",
}


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the saved LightGBM model bundle and schema metadata."""
    return joblib.load(model_path)


def _get_dagshub_credentials() -> tuple[str, str]:
    """Read DagsHub credentials from environment variables or Streamlit secrets."""
    user = os.getenv("DAGSHUB_USER", "").strip()
    token = os.getenv("DAGSHUB_TOKEN", "").strip()
    if user and token:
        return user, token

    try:
        import streamlit as st

        if not user and "DAGSHUB_USER" in st.secrets:
            user = str(st.secrets["DAGSHUB_USER"]).strip()
        if not token and "DAGSHUB_TOKEN" in st.secrets:
            token = str(st.secrets["DAGSHUB_TOKEN"]).strip()
    except Exception:
        pass

    return user, token


def ensure_processed_data_available(
    data_path: Path = DEFAULT_DATA_PATH,
    fallback_path: Path = FALLBACK_DATA_PATH,
) -> Path:
    """Return the DVC-tracked dataset, app_data fallback copy, or pull via DVC if missing."""
    if data_path.exists():
        return data_path

    if data_path == DEFAULT_DATA_PATH and fallback_path.exists():
        return fallback_path

    dvc_pointer = Path(f"{data_path}.dvc")
    if not dvc_pointer.exists():
        raise FileNotFoundError(f"Processed dataset and DVC pointer not found: {data_path}")

    dagshub_user, dagshub_token = _get_dagshub_credentials()
    dvc_exe = [sys.executable, "-m", "dvc"]

    if dagshub_user and dagshub_token:
        for option, value in (
            ("auth", "basic"),
            ("user", dagshub_user),
            ("password", dagshub_token),
        ):
            auth_res = subprocess.run(
                [*dvc_exe, "remote", "modify", "--local", "origin", option, value],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            if auth_res.returncode != 0:
                raise RuntimeError("Failed to configure local DVC credentials for remote retrieval.")

    target_arg = str(dvc_pointer.relative_to(ROOT)) if dvc_pointer.is_relative_to(ROOT) else str(dvc_pointer)
    pull_res = subprocess.run(
        [*dvc_exe, "pull", target_arg],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if pull_res.returncode != 0 or not data_path.exists():
        detail = (pull_res.stderr or pull_res.stdout or "").strip()
        if dagshub_token and dagshub_token in detail:
            detail = detail.replace(dagshub_token, "***")
        hint = (
            "Processed dataset is missing and `dvc pull` failed. "
            "Set DAGSHUB_USER and DAGSHUB_TOKEN in Streamlit Secrets or environment variables, "
            "or run `dvc pull` locally."
        )
        raise RuntimeError(f"{hint} ({detail})" if detail else hint)
    return data_path


def load_reference_data(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load processed food price history used for market/commodity lookups and defaults."""
    resolved_path = ensure_processed_data_available(data_path)
    df = pd.read_csv(resolved_path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "market_name", "commodity_name"]).reset_index(drop=True)


def build_prediction_features(
    market_meta: dict[str, Any],
    commodity_meta: dict[str, Any],
    year: int,
    month: int,
    current_price: float,
    lag_1m: float,
    lag_2m: float,
    lag_3m: float,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Construct a 1-row feature DataFrame matching training preprocessing exactly."""
    if any(p <= 0 for p in (current_price, lag_1m, lag_2m, lag_3m)):
        raise ValueError("All prices (current and 1-3 month lags) must be greater than 0.")
    if not 1 <= int(month) <= 12:
        raise ValueError("Month must be between 1 and 12.")

    month_int = int(month)
    quarter = ((month_int - 1) // 3) + 1
    month_sin = float(np.sin(2 * np.pi * month_int / 12.0))
    month_cos = float(np.cos(2 * np.pi * month_int / 12.0))

    window_prices = np.array([current_price, lag_1m, lag_2m], dtype=float)
    rolling_mean_3m = float(np.mean(window_prices))
    rolling_std_3m = float(np.std(window_prices, ddof=0))
    price_diff_1m = float(current_price - lag_1m)
    pct_change_1m = float(price_diff_1m / lag_1m)

    row = {
        "admin1_name": str(market_meta["admin1_name"]),
        "admin2_name": str(market_meta["admin2_name"]),
        "market_name": str(market_meta["market_name"]),
        "commodity_category": str(commodity_meta["commodity_category"]),
        "commodity_name": str(commodity_meta["commodity_name"]),
        "unit": str(commodity_meta["unit"]),
        "year": int(year),
        "month": month_int,
        "quarter": quarter,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "lat": float(market_meta["lat"]),
        "lon": float(market_meta["lon"]),
        "current_price": float(current_price),
        "lag_1m": float(lag_1m),
        "lag_2m": float(lag_2m),
        "lag_3m": float(lag_3m),
        "rolling_mean_3m": rolling_mean_3m,
        "rolling_std_3m": rolling_std_3m,
        "price_diff_1m": price_diff_1m,
        "pct_change_1m": pct_change_1m,
    }

    input_df = pd.DataFrame([row])[bundle["features"]]
    for col, categories in bundle["category_levels"].items():
        input_df[col] = pd.Categorical(input_df[col], categories=categories)

    return input_df


def summarize_explanation(
    contributions: pd.DataFrame,
    current_price: float,
    predicted_delta: float,
    predicted_price: float,
    unit_label: str = "Unit",
) -> str:
    """Create a plain-English summary of why the model predicted this price change."""
    direction = "increase" if predicted_delta > 0.5 else "decrease" if predicted_delta < -0.5 else "remain nearly unchanged"
    price_unit = f"LKR/{unit_label}"
    top_up = contributions[contributions["shap_value"] > 0].head(2)
    top_down = contributions[contributions["shap_value"] < 0].head(2)

    parts = [
        f"Starting from the current price of **{current_price:.2f} {price_unit}**, the model predicts a "
        f"monthly change of **{predicted_delta:+.2f} {price_unit}**, giving an estimated next-month price "
        f"of **{predicted_price:.2f} {price_unit}** (expected to {direction})."
    ]

    if not top_up.empty:
        up_str = ", ".join(
            f"**{r['label']}** ({r['shap_value']:+.2f} {price_unit})" for _, r in top_up.iterrows()
        )
        parts.append(f"Main upward factors: {up_str}.")
    if not top_down.empty:
        down_str = ", ".join(
            f"**{r['label']}** ({r['shap_value']:+.2f} {price_unit})" for _, r in top_down.iterrows()
        )
        parts.append(f"Main downward factors: {down_str}.")

    return " ".join(parts)


def predict_next_month_price(input_df: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    """Predict price delta, reconstruct final LKR price, and compute SHAP feature drivers."""
    model = bundle["model"]
    current_price = float(input_df["current_price"].iloc[0])
    unit_label = str(input_df["unit"].iloc[0])

    predicted_delta = float(model.predict(input_df)[0])
    predicted_price = float(np.clip(current_price + predicted_delta, a_min=0.0, a_max=None))

    explainer = shap.TreeExplainer(model)
    explanation = explainer(input_df)
    shap_vals = np.asarray(explanation.values[0], dtype=float)
    base_value = float(np.asarray(explanation.base_values[0]).item())

    contributions = pd.DataFrame(
        {
            "feature": bundle["features"],
            "label": [FEATURE_LABELS.get(f, f) for f in bundle["features"]],
            "value": [input_df[f].iloc[0] for f in bundle["features"]],
            "shap_value": shap_vals,
            "abs_shap": np.abs(shap_vals),
        }
    ).sort_values("abs_shap", ascending=False).reset_index(drop=True)

    summary_text = summarize_explanation(
        contributions=contributions,
        current_price=current_price,
        predicted_delta=predicted_delta,
        predicted_price=predicted_price,
        unit_label=unit_label,
    )

    return {
        "current_price": current_price,
        "predicted_delta": predicted_delta,
        "predicted_price": predicted_price,
        "pct_change_pred": (predicted_delta / current_price) * 100.0,
        "base_value": base_value,
        "contributions": contributions,
        "summary_text": summary_text,
    }
