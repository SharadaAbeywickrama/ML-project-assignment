import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_validation import validate_processed_data  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "food_price_processed.csv"
MODEL_PATH = ROOT / "models" / "lightgbm_food_price_model.pkl"
REPORT_PATH = ROOT / "reports" / "model_evaluation.txt"
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "Sri Lanka Food Price Prediction"

TARGET = "target_next_month_price"

# Step 5: Features available at prediction time (no target leakage)
CATEGORICAL_FEATURES = [
    "admin1_name",
    "admin2_name",
    "market_name",
    "commodity_category",
    "commodity_name",
    "unit",
]

NUMERIC_FEATURES = [
    "year",
    "month",
    "quarter",
    "month_sin",
    "month_cos",
    "lat",
    "lon",
    "current_price",
    "lag_1m",
    "lag_2m",
    "lag_3m",
    "rolling_mean_3m",
    "rolling_std_3m",
    "price_diff_1m",
    "pct_change_1m",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics on the LKR price scale."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "mape": float(np.mean(np.abs((y_true_arr - y_pred_arr) / y_true_arr)) * 100.0),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train_delta: pd.Series,
    X_val: pd.DataFrame,
    y_val_delta: pd.Series,
    val_current_price: pd.Series,
    val_true_price: pd.Series,
) -> tuple[dict, float]:
    """Tune LightGBM hyperparameters on the chronological validation split."""
    best_val_mae = float("inf")
    best_params: dict = {}

    for objective in ("regression", "huber", "regression_l1"):
        for num_leaves in (15, 31):
            for min_child_samples in (30, 50, 100):
                for reg_lambda in (5.0, 20.0):
                    candidate = LGBMRegressor(
                        objective=objective,
                        n_estimators=1000,
                        learning_rate=0.02,
                        num_leaves=num_leaves,
                        min_child_samples=min_child_samples,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=reg_lambda,
                        random_state=42,
                        verbosity=-1,
                    )
                    candidate.fit(
                        X_train,
                        y_train_delta,
                        eval_set=[(X_val, y_val_delta)],
                        callbacks=[early_stopping(50, verbose=False)],
                    )
                    val_pred_price = val_current_price.to_numpy() + candidate.predict(X_val)
                    val_mae = mean_absolute_error(val_true_price, val_pred_price)
                    if val_mae < best_val_mae:
                        best_val_mae = val_mae
                        best_params = {
                            "objective": objective,
                            "learning_rate": 0.02,
                            "n_estimators": max(int(candidate.best_iteration_), 20),
                            "num_leaves": num_leaves,
                            "min_child_samples": min_child_samples,
                            "subsample": 0.8,
                            "subsample_freq": 1,
                            "colsample_bytree": 0.8,
                            "reg_alpha": 1.0,
                            "reg_lambda": reg_lambda,
                            "random_state": 42,
                            "verbosity": -1,
                        }

    return best_params, best_val_mae


def main() -> None:
    """Train baselines and tuned LightGBM on a 60/20/20 chronological split."""
    print("Loading processed food price dataset...")
    df = pd.read_csv(DATA_PATH)
    df = validate_processed_data(df)
    print("Processed dataset passed Pandera validation.")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "market_name", "commodity_name"]).reset_index(drop=True)

    # Step 6: Chronological 60% Training / 20% Validation / 20% Testing split by date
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

    print(
        f"Chronological 60/20/20 split -> "
        f"Train: {train_mask.sum()} ({val_idx} months), "
        f"Validation: {val_mask.sum()} ({test_idx - val_idx} months), "
        f"Test: {test_mask.sum()} ({n_dates - test_idx} months)"
    )
    print(f"Validation period starts: {pd.Timestamp(val_start_date).date()}")
    print(f"Test period starts:       {pd.Timestamp(test_start_date).date()}")

    y_test = df.loc[test_mask, TARGET]

    # 1. Persistence baseline (next month price == current month price)
    persistence_metrics = compute_metrics(
        y_test, df.loc[test_mask, "current_price"].to_numpy()
    )

    # 2. Linear Regression baseline (fitted on Train + Validation)
    lr_preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", lr_preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    lr_pipeline.fit(df.loc[train_full_mask, FEATURES], df.loc[train_full_mask, TARGET])
    lr_preds = lr_pipeline.predict(df.loc[test_mask, FEATURES])
    lr_metrics = compute_metrics(y_test, lr_preds)

    # 3. LightGBM Regressor predicting monthly price change (delta = target - current_price)
    df_lgb = df.copy()
    category_levels: dict[str, list[str]] = {}
    for col in CATEGORICAL_FEATURES:
        df_lgb[col] = df_lgb[col].astype("category")
        category_levels[col] = list(df_lgb[col].cat.categories)

    delta_target = df_lgb[TARGET] - df_lgb["current_price"]

    print("\nTuning LightGBM hyperparameters on chronological validation split...")
    best_params, best_val_mae = tune_lightgbm(
        df_lgb.loc[train_mask, FEATURES],
        delta_target.loc[train_mask],
        df_lgb.loc[val_mask, FEATURES],
        delta_target.loc[val_mask],
        df_lgb.loc[val_mask, "current_price"],
        df_lgb.loc[val_mask, TARGET],
    )

    # Refit best tuned LightGBM on Train + Validation before final test evaluation
    final_model = LGBMRegressor(**best_params)
    final_model.fit(
        df_lgb.loc[train_full_mask, FEATURES],
        delta_target.loc[train_full_mask],
    )

    test_pred_delta = final_model.predict(df_lgb.loc[test_mask, FEATURES])
    test_pred_price = np.clip(
        df_lgb.loc[test_mask, "current_price"].to_numpy() + test_pred_delta,
        a_min=0.0,
        a_max=None,
    )
    lgbm_metrics = compute_metrics(y_test, test_pred_price)

    report = (
        "SRI LANKA FOOD PRICE PREDICTION\n"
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
        "TUNED LIGHTGBM CONFIGURATION (DELTA TARGET)\n"
        "--------------------------------------------------------------------\n"
        f"Validation MAE (best): {best_val_mae:.4f} LKR\n"
        f"Best parameters: {best_params}\n\n"
        "HELD-OUT TEST SET COMPARISON\n"
        "--------------------------------------------------------------------\n"
        f"Persistence Baseline -> MAE: {persistence_metrics['mae']:.4f} LKR | "
        f"RMSE: {persistence_metrics['rmse']:.4f} LKR | "
        f"MAPE: {persistence_metrics['mape']:.2f}% | "
        f"R2: {persistence_metrics['r2']:.4f}\n"
        f"Linear Regression    -> MAE: {lr_metrics['mae']:.4f} LKR | "
        f"RMSE: {lr_metrics['rmse']:.4f} LKR | "
        f"MAPE: {lr_metrics['mape']:.2f}% | "
        f"R2: {lr_metrics['r2']:.4f}\n"
        f"Tuned LightGBM       -> MAE: {lgbm_metrics['mae']:.4f} LKR | "
        f"RMSE: {lgbm_metrics['rmse']:.4f} LKR | "
        f"MAPE: {lgbm_metrics['mape']:.2f}% | "
        f"R2: {lgbm_metrics['r2']:.4f}\n"
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": final_model,
        "target_mode": "delta",
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "features": FEATURES,
        "category_levels": category_levels,
        "best_params": best_params,
        "split_dates": {
            "val_start_date": str(pd.Timestamp(val_start_date).date()),
            "test_start_date": str(pd.Timestamp(test_start_date).date()),
        },
        "test_metrics": lgbm_metrics,
        "baselines": {
            "persistence": persistence_metrics,
            "linear_regression": lr_metrics,
        },
    }
    joblib.dump(artifact, MODEL_PATH)
    REPORT_PATH.write_text(report, encoding="utf-8")

    # Log baselines and tuned LightGBM experiment runs to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    split_params = {
        "split_strategy": "60/20/20_chronological",
        "features": len(FEATURES),
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "test_rows": int(test_mask.sum()),
    }

    with mlflow.start_run(run_name="Persistence_Baseline"):
        mlflow.log_params({"model": "Persistence", "target": "next_month_price", **split_params})
        mlflow.log_metrics(
            {
                "MAE": persistence_metrics["mae"],
                "RMSE": persistence_metrics["rmse"],
                "MAPE": persistence_metrics["mape"],
                "R2": persistence_metrics["r2"],
            }
        )

    with mlflow.start_run(run_name="LinearRegression_Baseline"):
        mlflow.log_params({"model": "LinearRegression", "target": "next_month_price", **split_params})
        mlflow.log_metrics(
            {
                "MAE": lr_metrics["mae"],
                "RMSE": lr_metrics["rmse"],
                "MAPE": lr_metrics["mape"],
                "R2": lr_metrics["r2"],
            }
        )

    with mlflow.start_run(run_name="LightGBM_Delta_Tuned"):
        mlflow.log_params(
            {
                "model": "LightGBM",
                "target": "price_delta",
                **split_params,
                **best_params,
            }
        )
        mlflow.log_metrics(
            {
                "val_MAE": best_val_mae,
                "MAE": lgbm_metrics["mae"],
                "RMSE": lgbm_metrics["rmse"],
                "MAPE": lgbm_metrics["mape"],
                "R2": lgbm_metrics["r2"],
            }
        )
        mlflow.lightgbm.log_model(final_model, name="lightgbm_model")
        mlflow.log_artifact(str(REPORT_PATH))

    print("\n" + report)
    print(f"Model bundle saved: {MODEL_PATH}")
    print(f"Evaluation saved:   {REPORT_PATH}")
    print(f"MLflow tracked at:  {MLFLOW_TRACKING_URI} (experiment: {MLFLOW_EXPERIMENT})")


if __name__ == "__main__":
    main()
