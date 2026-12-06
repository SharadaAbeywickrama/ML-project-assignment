import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURES,
    TARGET,
    compute_metrics,
)

OUT_DIR = Path(__file__).resolve().parent
MODEL_PATH = OUT_DIR / "catboost_food_price_model.cbm"
REPORT_PATH = OUT_DIR / "catboost_evaluation.txt"
LGBM_MODEL_PATH = ROOT / "models" / "lightgbm_food_price_model.pkl"


def tune_catboost(
    X_train: pd.DataFrame,
    y_train_delta: pd.Series,
    X_val: pd.DataFrame,
    y_val_delta: pd.Series,
    val_current_price: pd.Series,
    val_true_price: pd.Series,
) -> tuple[dict, float]:
    """Tune CatBoostRegressor hyperparameters on the chronological validation split."""
    train_pool = Pool(X_train, y_train_delta, cat_features=CATEGORICAL_FEATURES)
    val_pool = Pool(X_val, y_val_delta, cat_features=CATEGORICAL_FEATURES)

    best_val_mae = float("inf")
    best_params: dict = {}

    for loss_fn in ("RMSE", "MAE"):
        for depth in (4, 6):
            for lr in (0.03, 0.05):
                for l2_reg in (3.0, 10.0):
                    candidate = CatBoostRegressor(
                        loss_function=loss_fn,
                        iterations=1500,
                        learning_rate=lr,
                        depth=depth,
                        l2_leaf_reg=l2_reg,
                        random_seed=42,
                        allow_writing_files=False,
                        verbose=False,
                    )
                    candidate.fit(
                        train_pool,
                        eval_set=val_pool,
                        early_stopping_rounds=50,
                        verbose=False,
                    )
                    val_pred_price = np.clip(
                        val_current_price.to_numpy() + candidate.predict(val_pool),
                        a_min=0.0,
                        a_max=None,
                    )
                    val_mae = compute_metrics(val_true_price, val_pred_price)["mae"]
                    if val_mae < best_val_mae:
                        best_val_mae = val_mae
                        best_iter = candidate.get_best_iteration()
                        best_params = {
                            "loss_function": loss_fn,
                            "iterations": max(int(best_iter) + 1, 20) if best_iter is not None else 200,
                            "learning_rate": lr,
                            "depth": depth,
                            "l2_leaf_reg": l2_reg,
                            "random_seed": 42,
                            "allow_writing_files": False,
                            "verbose": False,
                        }

    return best_params, best_val_mae


def main() -> None:
    """Train and evaluate CatBoost on the exact same 60/20/20 split and 21 features."""
    print("Loading processed food price dataset for CatBoost...")
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "market_name", "commodity_name"]).reset_index(drop=True)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    # Exact same 60% / 20% / 20% chronological split as src/train.py
    unique_dates = sorted(df["date"].unique())
    n_dates = len(unique_dates)
    val_idx = int(round(n_dates * 0.60))
    test_idx = int(round(n_dates * 0.80))

    val_start_date = unique_dates[val_idx]
    test_start_date = unique_dates[test_idx]

    train_mask = df["date"] < val_start_date
    val_mask = (df["date"] >= val_start_date) & (df["date"] < test_start_date)
    train_full_mask = df["date"] < test_start_date
    test_mask = df["date"] >= test_start_date

    delta_target = df[TARGET] - df["current_price"]

    print("Tuning CatBoost hyperparameters on chronological validation split...")
    best_params, best_val_mae = tune_catboost(
        df.loc[train_mask, FEATURES],
        delta_target.loc[train_mask],
        df.loc[val_mask, FEATURES],
        delta_target.loc[val_mask],
        df.loc[val_mask, "current_price"],
        df.loc[val_mask, TARGET],
    )

    # Refit best CatBoost on Train + Validation (80%)
    full_train_pool = Pool(
        df.loc[train_full_mask, FEATURES],
        delta_target.loc[train_full_mask],
        cat_features=CATEGORICAL_FEATURES,
    )
    test_pool = Pool(df.loc[test_mask, FEATURES], cat_features=CATEGORICAL_FEATURES)

    final_model = CatBoostRegressor(**best_params)
    final_model.fit(full_train_pool)

    test_pred_delta = final_model.predict(test_pool)
    test_pred_price = np.clip(
        df.loc[test_mask, "current_price"].to_numpy() + test_pred_delta,
        a_min=0.0,
        a_max=None,
    )
    cb_metrics = compute_metrics(df.loc[test_mask, TARGET], test_pred_price)

    # Load LightGBM and baseline metrics for direct apples-to-apples comparison
    comparison_lines = []
    if LGBM_MODEL_PATH.exists():
        lgbm_bundle = joblib.load(LGBM_MODEL_PATH)
        pm = lgbm_bundle["baselines"]["persistence"]
        lm = lgbm_bundle["baselines"]["linear_regression"]
        gm = lgbm_bundle["test_metrics"]
        comparison_lines.extend(
            [
                f"Persistence Baseline -> MAE: {pm['mae']:.4f} LKR | RMSE: {pm['rmse']:.4f} LKR | MAPE: {pm['mape']:.2f}% | R2: {pm['r2']:.4f}",
                f"Linear Regression    -> MAE: {lm['mae']:.4f} LKR | RMSE: {lm['rmse']:.4f} LKR | MAPE: {lm['mape']:.2f}% | R2: {lm['r2']:.4f}",
                f"Tuned LightGBM       -> MAE: {gm['mae']:.4f} LKR | RMSE: {gm['rmse']:.4f} LKR | MAPE: {gm['mape']:.2f}% | R2: {gm['r2']:.4f}",
            ]
        )
    comparison_lines.append(
        f"Tuned CatBoost       -> MAE: {cb_metrics['mae']:.4f} LKR | RMSE: {cb_metrics['rmse']:.4f} LKR | MAPE: {cb_metrics['mape']:.2f}% | R2: {cb_metrics['r2']:.4f}"
    )

    report = (
        "SRI LANKA FOOD PRICE PREDICTION — CATBOOST MODEL\n"
        "MODEL TRAINING, TUNING & EVALUATION (60/20/20 CHRONOLOGICAL SPLIT)\n"
        "====================================================================\n\n"
        f"Features ({len(FEATURES)}): {', '.join(FEATURES)}\n\n"
        f"Train records (60%):         {train_mask.sum()} "
        f"({df.loc[train_mask, 'date'].min().date()} to {df.loc[train_mask, 'date'].max().date()})\n"
        f"Validation records (20%):    {val_mask.sum()} "
        f"({pd.Timestamp(val_start_date).date()} to {df.loc[val_mask, 'date'].max().date()})\n"
        f"Full Train refit (80%):      {train_full_mask.sum()}\n"
        f"Test records (20% held-out): {test_mask.sum()} "
        f"({pd.Timestamp(test_start_date).date()} to {df.loc[test_mask, 'date'].max().date()})\n\n"
        "TUNED CATBOOST CONFIGURATION (DELTA TARGET)\n"
        "--------------------------------------------------------------------\n"
        f"Validation MAE (best): {best_val_mae:.4f} LKR\n"
        f"Best parameters: {best_params}\n\n"
        "HELD-OUT TEST SET COMPARISON\n"
        "--------------------------------------------------------------------\n"
        + "\n".join(comparison_lines)
        + "\n"
    )

    final_model.save_model(str(MODEL_PATH))
    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"CatBoost model saved: {MODEL_PATH}")
    print(f"Evaluation saved:     {REPORT_PATH}")


if __name__ == "__main__":
    main()
