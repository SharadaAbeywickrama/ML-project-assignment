import calendar
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.predict import (
    build_prediction_features,
    load_model_bundle,
    load_reference_data,
    predict_next_month_price,
)

st.set_page_config(
    page_title="Sri Lanka Food Price Predictor",
    page_icon="🇱🇰",
    layout="wide",
)


@st.cache_resource
def get_bundle():
    return load_model_bundle()


@st.cache_data
def get_reference_data():
    try:
        for secret_key in ("DAGSHUB_USER", "DAGSHUB_TOKEN"):
            if not os.getenv(secret_key) and secret_key in st.secrets:
                os.environ[secret_key] = str(st.secrets[secret_key])
    except Exception:
        pass
    return load_reference_data()


def next_month_label(year: int, month: int) -> str:
    next_m = 1 if month == 12 else month + 1
    next_y = year + 1 if month == 12 else year
    return f"{calendar.month_name[next_m]} {next_y}"


HDX_HAPI_URL = "https://data.humdata.org/dataset/hdx-hapi-lka"
WFP_SOURCE_URL = "https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka"


def main():
    bundle = get_bundle()
    try:
        ref_df = get_reference_data()
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(f"Unable to load processed dataset: {exc}")
        st.stop()

    st.title("🇱🇰 Sri Lanka Next-Month Food Price Predictor")
    st.caption(
        "Powered by a tuned LightGBM delta-target regressor trained on "
        f"[HDX HAPI Sri Lanka Food Prices]({HDX_HAPI_URL}) "
        f"(sourced from [WFP Market Monitoring]({WFP_SOURCE_URL}); 25 districts, 36 markets, 33 commodities)."
    )

    # Sidebar: model & evaluation snapshot
    with st.sidebar:
        st.header("Model Performance (Test Set)")
        tm = bundle["test_metrics"]
        pm = bundle["baselines"]["persistence"]
        lm = bundle["baselines"]["linear_regression"]
        st.metric("Tuned LightGBM MAE", f"{tm['mae']:.2f} LKR", f"{tm['mae'] - pm['mae']:+.2f} vs Persistence", delta_color="inverse")
        st.write(f"**RMSE:** {tm['rmse']:.2f} LKR | **R²:** {tm['r2']:.4f}")
        st.write(f"**Persistence MAE:** {pm['mae']:.2f} LKR")
        st.write(f"**Linear Regression MAE:** {lm['mae']:.2f} LKR")
        st.divider()
        st.info(
            "The model predicts the monthly change (**Δ LKR**) using the exact 21 training features "
            "and reconstructs the final price via `current_price + predicted_delta`."
        )
        st.divider()
        st.subheader("Data Source")
        st.markdown(
            f"- **Dataset:** [HDX HAPI — Sri Lanka Food Prices]({HDX_HAPI_URL})\n"
            f"- **Primary Source:** [WFP Sri Lanka Food Prices]({WFP_SOURCE_URL})\n"
            "- **Original Dense Retail Coverage:** **June 2023 – September 2025** "
            "(28 consecutive months in `hdx_hapi_food_price_lka.csv`; full raw file spans 2017–2025).\n"
            "- **Modeling Observations:** September 2023 – August 2025 "
            "(using June–August 2023 for initial 3-month lags and September 2025 as the final target)."
        )

    # Build exact market and commodity lookup tables from processed history
    markets_df = (
        ref_df[["market_name", "admin1_name", "admin2_name", "lat", "lon"]]
        .drop_duplicates("market_name")
        .sort_values("market_name")
    )
    commodities_df = (
        ref_df[["commodity_name", "commodity_category", "unit"]]
        .drop_duplicates("commodity_name")
        .sort_values("commodity_name")
    )

    st.subheader("1. Select Market, Commodity & Observation Month")
    col_loc, col_item, col_date = st.columns(3)

    with col_loc:
        market_list = markets_df["market_name"].tolist()
        default_mkt = market_list.index("Colombo City") if "Colombo City" in market_list else 0
        selected_market = st.selectbox("Market", market_list, index=default_mkt)
        market_meta = markets_df[markets_df["market_name"] == selected_market].iloc[0].to_dict()
        st.caption(
            f"Province: **{market_meta['admin1_name']}** | District: **{market_meta['admin2_name']}** "
            f"({market_meta['lat']:.2f}, {market_meta['lon']:.2f})"
        )

    with col_item:
        commodity_list = commodities_df["commodity_name"].tolist()
        default_comm = commodity_list.index("Rice (white)") if "Rice (white)" in commodity_list else 0
        selected_commodity = st.selectbox("Commodity", commodity_list, index=default_comm)
        commodity_meta = commodities_df[commodities_df["commodity_name"] == selected_commodity].iloc[0].to_dict()
        st.caption(f"Category: **{commodity_meta['commodity_category']}** | Unit: **{commodity_meta['unit']}**")

    # Lookup latest available history for selected (market, commodity) or commodity fallback
    pair_hist = ref_df[
        (ref_df["market_name"] == selected_market) & (ref_df["commodity_name"] == selected_commodity)
    ].sort_values("date")
    if pair_hist.empty:
        fallback = ref_df[ref_df["commodity_name"] == selected_commodity].sort_values("date")
        latest_row = fallback.iloc[-1]
        st.warning(
            f"No exact historical series for {selected_commodity} at {selected_market}; "
            f"defaults pre-filled from {latest_row['market_name']}. Adjust prices below as needed."
        )
    else:
        latest_row = pair_hist.iloc[-1]

    with col_date:
        default_year = int(latest_row["year"])
        default_month = int(latest_row["month"])
        selected_year = st.number_input("Current Observation Year", min_value=2023, max_value=2030, value=default_year, step=1)
        selected_month = st.selectbox(
            "Current Observation Month",
            options=list(range(1, 13)),
            index=default_month - 1,
            format_func=lambda m: f"{m:02d} — {calendar.month_name[m]}",
        )
        st.caption(
            f"Forecast target: **{next_month_label(int(selected_year), int(selected_month))}** "
            "(historical demonstration from dataset records, not a live feed)"
        )

    unit_label = commodity_meta["unit"]
    st.subheader(f"2. Enter Current & Recent Monthly Prices (LKR/{unit_label})")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    # Key inputs by market+commodity so defaults refresh cleanly when selection changes
    state_prefix = f"{selected_market}__{selected_commodity}"
    with p_col1:
        current_price = st.number_input(
            f"Current Price (t) (LKR/{unit_label})",
            min_value=1.0,
            value=float(round(latest_row["current_price"], 2)),
            step=5.0,
            key=f"cur_{state_prefix}",
        )
    with p_col2:
        lag_1m = st.number_input(
            "1 Month Ago (lag_1m)",
            min_value=1.0,
            value=float(round(latest_row["lag_1m"], 2)),
            step=5.0,
            key=f"l1_{state_prefix}",
        )
    with p_col3:
        lag_2m = st.number_input(
            "2 Months Ago (lag_2m)",
            min_value=1.0,
            value=float(round(latest_row["lag_2m"], 2)),
            step=5.0,
            key=f"l2_{state_prefix}",
        )
    with p_col4:
        lag_3m = st.number_input(
            "3 Months Ago (lag_3m)",
            min_value=1.0,
            value=float(round(latest_row["lag_3m"], 2)),
            step=5.0,
            key=f"l3_{state_prefix}",
        )

    input_df = build_prediction_features(
        market_meta=market_meta,
        commodity_meta=commodity_meta,
        year=int(selected_year),
        month=int(selected_month),
        current_price=float(current_price),
        lag_1m=float(lag_1m),
        lag_2m=float(lag_2m),
        lag_3m=float(lag_3m),
        bundle=bundle,
    )

    result = predict_next_month_price(input_df, bundle)
    if st.button("Recalculate Prediction", type="primary", width="stretch"):
        result = predict_next_month_price(input_df, bundle)

    st.divider()
    target_label = next_month_label(int(selected_year), int(selected_month))
    obs_label = f"{calendar.month_name[int(selected_month)]} {int(selected_year)}"
    st.subheader(f"3. Forecast Demonstration for {target_label} (from {obs_label} inputs)")
    st.caption(
        "Note: Pre-filled dates and prices come from historical HDX HAPI records (up to August 2025 predicting "
        "September 2025) to demonstrate the model—not a live market feed. Adjust any values above for custom scenarios."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Current Price (t)", f"{result['current_price']:.2f} LKR/{unit_label}")
    m2.metric(
        "Predicted Change (Δ)",
        f"{result['predicted_delta']:+.2f} LKR/{unit_label}",
        f"{result['pct_change_pred']:+.2f}%",
    )
    m3.metric(
        f"Predicted Price (LKR/{unit_label})",
        f"{result['predicted_price']:.2f} LKR/{unit_label}",
        f"current_price ({result['current_price']:.2f}) + Δ ({result['predicted_delta']:+.2f}) LKR/{unit_label}",
    )

    st.success(result["summary_text"])

    chart_col, exp_col = st.columns(2)

    with chart_col:
        st.markdown(f"**Recent Price Trajectory & Forecast (LKR/{unit_label})**")
        periods = ["t - 3m", "t - 2m", "t - 1m", "Current (t)", "Forecast (t + 1m)"]
        values = [lag_3m, lag_2m, lag_1m, current_price, result["predicted_price"]]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(periods[:4], values[:4], marker="o", linewidth=2, color="#2b6cb0", label="Historical / Current")
        ax.plot(periods[3:], values[3:], marker="D", linewidth=2, linestyle="--", color="#dd6b20", label="Forecast")
        ax.set_ylabel(f"Price (LKR/{unit_label})")
        ax.set_title(f"{selected_commodity} — {selected_market}")
        ax.grid(alpha=0.3)
        ax.legend()
        for idx, val in enumerate(values):
            ax.annotate(f"{val:.1f}", (periods[idx], val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with exp_col:
        st.markdown(f"**Why the Model Predicted This Change (SHAP Drivers in LKR/{unit_label})**")
        top_k = result["contributions"].head(8).iloc[::-1]
        colors = ["#c53030" if v > 0 else "#2b6cb0" for v in top_k["shap_value"]]
        fig2, ax2 = plt.subplots(figsize=(6.5, 4))
        ax2.barh(top_k["label"], top_k["shap_value"], color=colors)
        ax2.axvline(0, color="#4a5568", linewidth=1)
        ax2.set_xlabel(f"Contribution to Predicted Price Change Δ (LKR/{unit_label})")
        ax2.set_title(
            f"Base E[Δ] = {result['base_value']:+.2f} LKR/{unit_label} → "
            f"Predicted Δ = {result['predicted_delta']:+.2f} LKR/{unit_label}"
        )
        ax2.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    with st.expander("Inspect Exact 21 Model Input Features & SHAP Breakdown"):
        display_df = result["contributions"][["feature", "label", "value", "shap_value"]].copy()
        display_df["value"] = display_df["value"].astype(str)
        display_df["shap_value"] = display_df["shap_value"].round(4)
        st.caption(
            f"Showing all {len(display_df)} model features: "
            f"Base E[Δ] ({result['base_value']:+.4f}) + Sum of SHAP ({result['contributions']['shap_value'].sum():+.4f}) = "
            f"Predicted Δ ({result['predicted_delta']:+.4f} LKR/{unit_label})."
        )
        st.dataframe(display_df, width="stretch", height=775, hide_index=True)
        st.write("**Exact 21-column model input row sent to LightGBM (matches training schema):**")
        st.dataframe(input_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
