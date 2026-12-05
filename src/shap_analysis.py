from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "food_price_processed.csv"
MODEL_PATH = ROOT / "models" / "lightgbm_food_price_model.pkl"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "shap_summary.txt"


def load_test_data(bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed data and recreate the exact held-out chronological test split."""
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "market_name", "commodity_name"]).reset_index(drop=True)

    test_start = pd.Timestamp(bundle["split_dates"]["test_start_date"])
    test_df = df[df["date"] >= test_start].reset_index(drop=True)

    X_test = test_df[bundle["features"]].copy()
    for col, categories in bundle["category_levels"].items():
        X_test[col] = pd.Categorical(X_test[col], categories=categories)

    return test_df, X_test


def select_representative_sample(test_df: pd.DataFrame, pred_delta: np.ndarray) -> int:
    """Pick an accurate, non-trivial test prediction for the individual waterfall plot."""
    work = test_df.copy()
    work["pred_delta"] = pred_delta
    work["pred_price"] = np.clip(work["current_price"] + pred_delta, a_min=0.0, a_max=None)
    work["abs_err"] = (work["pred_price"] - work["target_next_month_price"]).abs()

    candidates = work[
        (work["market_name"] == "Colombo City")
        & (work["pred_delta"].abs() >= 15.0)
        & (work["commodity_category"] == "vegetables and fruits")
    ].sort_values("abs_err")

    if not candidates.empty:
        return int(candidates.index[0])

    fallback = work[work["pred_delta"].abs() >= 10.0].sort_values("abs_err")
    return int(fallback.index[0]) if not fallback.empty else 0


def main() -> None:
    """Compute SHAP values for the delta-target LightGBM model and save 4 explainability plots."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading saved LightGBM model bundle and held-out test split...")
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    features = bundle["features"]

    test_df, X_test = load_test_data(bundle)
    pred_delta = model.predict(X_test)
    pred_price = np.clip(test_df["current_price"].to_numpy() + pred_delta, a_min=0.0, a_max=None)

    # Verify metrics are evaluated on reconstructed LKR prices (not delta)
    y_true = test_df["target_next_month_price"].to_numpy()
    reconstructed_mae = mean_absolute_error(y_true, pred_price)
    reconstructed_rmse = float(np.sqrt(mean_squared_error(y_true, pred_price)))
    reconstructed_r2 = r2_score(y_true, pred_price)

    print("Computing TreeExplainer SHAP values for delta predictions...")
    explainer = shap.TreeExplainer(model)
    sv = explainer(X_test)

    # Verify SHAP additivity: base_value + sum(SHAP) == predicted delta
    reconstructed_delta = sv.base_values + sv.values.sum(axis=1)
    max_additivity_diff = float(np.max(np.abs(reconstructed_delta - pred_delta)))
    print(f"SHAP additivity max |diff| vs predicted delta: {max_additivity_diff:.2e}")

    # Convert categorical columns to integer codes only for SHAP color display in beeswarm
    X_display = X_test.copy()
    for col in bundle["categorical_features"]:
        X_display[col] = X_display[col].cat.codes

    sv_display = shap.Explanation(
        values=sv.values,
        base_values=sv.base_values,
        data=X_display.to_numpy(),
        feature_names=features,
    )

    # 1. SHAP Summary Plot (beeswarm on delta target)
    plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(sv_display, max_display=15, show=False)
    plt.title("SHAP Summary Plot — Feature Impact on Predicted Price Change (Δ LKR)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. SHAP Feature Importance Plot (mean |SHAP|)
    plt.figure(figsize=(10, 6))
    shap.plots.bar(sv_display, max_display=15, show=False)
    plt.title("SHAP Feature Importance — Mean |SHAP| Impact on Price Change (LKR)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. SHAP Dependence Plot (top price-level & momentum drivers)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    shap.plots.scatter(
        sv[:, "current_price"],
        color=sv[:, "rolling_mean_3m"],
        ax=axes[0],
        show=False,
    )
    axes[0].set_title("SHAP Dependence: current_price (colored by rolling_mean_3m)")
    axes[0].set_ylabel("SHAP value for Δ price (LKR)")

    shap.plots.scatter(
        sv[:, "price_diff_1m"],
        color=sv[:, "month"],
        ax=axes[1],
        show=False,
    )
    axes[1].set_title("SHAP Dependence: price_diff_1m (colored by month)")
    axes[1].set_ylabel("SHAP value for Δ price (LKR)")

    plt.suptitle("SHAP Dependence Plots — How Key Drivers Shape Next-Month Price Change", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Individual Prediction Explanation (waterfall + reconstructed LKR price annotation)
    idx = select_representative_sample(test_df, pred_delta)
    row = test_df.iloc[idx]
    cur_p = float(row["current_price"])
    d_p = float(pred_delta[idx])
    rec_p = float(pred_price[idx])
    act_p = float(row["target_next_month_price"])

    plt.figure(figsize=(11, 7))
    shap.plots.waterfall(sv[idx], max_display=12, show=False)
    plt.title(
        f"Individual Explanation: {row['commodity_name']} @ {row['market_name']} ({row['date'].date()})\n"
        f"Current: {cur_p:.2f} LKR + Predicted Δ: {d_p:+.2f} LKR = "
        f"Predicted Next Month: {rec_p:.2f} LKR (Actual: {act_p:.2f} LKR)",
        fontsize=10.5,
        pad=26,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save concise numerical summary report
    mean_abs_imp = pd.Series(np.abs(sv.values).mean(axis=0), index=features).sort_values(ascending=False)
    top_contrib = pd.Series(sv.values[idx], index=features).sort_values(key=np.abs, ascending=False)

    summary_lines = [
        "SRI LANKA FOOD PRICE PREDICTION — SHAP EXPLAINABILITY SUMMARY",
        "=" * 65,
        f"Held-out test records explained: {len(X_test)}",
        f"Reconstructed Price Metrics -> MAE: {reconstructed_mae:.4f} LKR | "
        f"RMSE: {reconstructed_rmse:.4f} LKR | R2: {reconstructed_r2:.4f}",
        f"SHAP Additivity Check (max |base + sum(SHAP) - pred_delta|): {max_additivity_diff:.2e}",
        "",
        "TOP 10 FEATURES BY MEAN |SHAP| (LKR IMPACT ON PRICE DELTA)",
        "-" * 65,
        mean_abs_imp.head(10).round(4).to_string(),
        "",
        "INDIVIDUAL WATERFALL EXPLANATION & PRICE RECONSTRUCTION",
        "-" * 65,
        f"Observation: {row['commodity_name']} | {row['market_name']} ({row['admin2_name']}) | {row['date'].date()}",
        f"Current price (t):          {cur_p:.2f} LKR",
        f"Base value E[Δ]:            {float(sv.base_values[idx]):+.2f} LKR",
        f"Sum of SHAP contributions:  {float(sv.values[idx].sum()):+.2f} LKR",
        f"Predicted change (Δ):       {d_p:+.2f} LKR",
        f"Reconstructed next price:   {rec_p:.2f} LKR",
        f"Actual next-month price:    {act_p:.2f} LKR",
        "",
        "Top 6 feature contributions for this sample (LKR):",
        top_contrib.head(6).round(4).to_string(),
        "",
        "Generated plots:",
        f"- {FIG_DIR / 'shap_summary.png'}",
        f"- {FIG_DIR / 'shap_feature_importance.png'}",
        f"- {FIG_DIR / 'shap_dependence.png'}",
        f"- {FIG_DIR / 'shap_waterfall.png'}",
    ]
    REPORT_PATH.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(summary_lines))


if __name__ == "__main__":
    main()
