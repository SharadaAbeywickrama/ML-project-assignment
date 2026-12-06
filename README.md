# Sri Lanka Food Price Prediction (CM3720 Machine Learning)

[![CI](https://github.com/SharadaAbeywickrama/ML-project-assignment/actions/workflows/ci.yml/badge.svg)](https://github.com/SharadaAbeywickrama/ML-project-assignment/actions/workflows/ci.yml)

Machine learning project for predicting next-month retail food prices (in LKR) across Sri Lankan districts and markets using the HDX HAPI Sri Lanka Food Prices dataset.

## Dataset Summary (Data Card)

- **Original source:** [HDX HAPI — Sri Lanka Food Prices](https://data.humdata.org/dataset/hdx-hapi-lka), derived from [WFP Sri Lanka Food Prices](https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka) (`data/raw/hdx_hapi_food_price_lka.csv`, DVC-tracked on DagsHub).
- **Published dataset link:** [food_price_processed.csv (GitHub)](https://github.com/SharadaAbeywickrama/ML-project-assignment/blob/main/app_data/food_price_processed.csv) — `20,583` rows × `23` columns with full Data Card in [reports/dataset_card.md](reports/dataset_card.md) (and below).
- **Record counts:**
  - Raw dataset (`hdx_hapi_food_price_lka.csv`): `31,471` rows, `22` columns (zero missing values, zero exact duplicates).
  - Processed modeling dataset (`food_price_processed.csv`): `20,583` rows, `23` columns (lag-aligned `Retail` observations).
- **Coverage:**
  - Full raw dataset: all 9 provinces, all 25 districts, 43 markets, and 42 commodities (`2017-01-15` to `2025-09-15`, currency `LKR`).
  - Dense continuous Retail coverage: **June 2023 – September 2025** (`28,778` rows across 28 consecutive months, 25 districts, 36 markets, and 33 commodities).
  - Processed lag-aligned modeling dataset: `20,583` observation rows (`September 2023 – August 2025`), using `June–August 2023` for initial 3-month lags and `September 2025` as the final next-month target.

### Column Descriptions (`food_price_processed.csv` — 23 Columns)

| Column | Type | Description |
|---|---|---|
| `date` | string (`YYYY-MM-DD`) | Observation month start date (`2023-09-15` to `2025-08-15`) |
| `year`, `month`, `quarter` | integer | Calendar year (`2023`–`2025`), month (`1`–`12`), and quarter (`1`–`4`) |
| `month_sin`, `month_cos` | float | Cyclical sine/cosine encoding of `month` |
| `admin1_name`, `admin2_name` | string | Sri Lankan province (9) and district (25) |
| `market_name` | string | Standardized Sri Lankan retail market name (36 markets) |
| `lat`, `lon` | float | Market geographic latitude and longitude |
| `commodity_category` | string | Food/fuel group (`cereals and tubers`, `vegetables and fruits`, `meat, fish and eggs`, `pulses and nuts`, `miscellaneous food`, `non-food`) |
| `commodity_name` | string | Monitored commodity name (33 retail commodities) |
| `unit` | string | Pricing unit (`KG`, `Unit`, `L`) |
| `current_price` | float | Current month retail price in LKR |
| `lag_1m`, `lag_2m`, `lag_3m` | float | Exact retail price 1, 2, and 3 calendar months earlier in LKR |
| `rolling_mean_3m`, `rolling_std_3m` | float | Causal 3-month mean and population standard deviation (`ddof=0`) over `[t-2, t-1, t]` |
| `price_diff_1m`, `pct_change_1m` | float | 1-month absolute (`current_price - lag_1m`) and relative price change |
| `target_next_month_price` | float | **Target:** retail price in the next calendar month (`t + 1`) in LKR |

- **Known limitations:**
  - Observations prior to `2023-06` are sparse (especially 2018–2022); 91.44% of raw records (`28,778` rows) fall in the dense monthly Retail window from `2023-06` to `2025-09`.
  - Wholesale records (`635` rows) appear only in 2020–2021, so preprocessing filters to Retail prices from `2023-06` onward.
  - Minor market spelling quirks in the raw file (`Keppetipola (DEC}`, `Mulaitivu` vs `Mullativu`) are standardized during preprocessing.
  - Short 2-year dense history and noisy monthly vegetable/produce shocks mean `target_next_month_price` closely tracks `current_price`, limiting gradient-boosted gains over a persistence baseline (`~2.7%` MAE reduction) while strongly outperforming Linear Regression (`72.97` → `61.10` LKR MAE).

## Project Structure

```text
├── data/
│   ├── raw/          # DVC-tracked raw HDX HAPI Sri Lanka food price CSV (.dvc pointer in Git)
│   └── processed/    # DVC-tracked lag-engineered modeling dataset (.dvc pointer in Git)
├── app_data/
│   └── food_price_processed.csv  # Public processed dataset copy for zero-auth Streamlit Cloud boot
├── .dvc/             # DVC configuration and local cache (cache ignored by Git)
├── models/           # Trained LightGBM model bundle (lightgbm_food_price_model.pkl)
├── notebooks/        # Exploratory data analysis notebook
├── reports/
│   └── figures/      # Generated EDA charts and evaluation figures
├── src/
│   ├── data_inspection.py   # Generates reports/data_quality_report.txt
│   ├── data_validation.py   # Pandera schemas & checks for raw/processed datasets
│   ├── preprocessing.py     # Generates & validates data/processed/food_price_processed.csv
│   ├── train.py             # Validates data, then tunes & evaluates LightGBM vs baselines
│   ├── shap_analysis.py     # Generates SHAP explainability plots & summary
│   └── predict.py           # Shared 21-feature inference & SHAP explanation helper
├── tests/
│   ├── test_pipeline.py     # Unit tests for feature alignment & price reconstruction
│   └── test_validation.py   # Unit tests for Pandera data validation schemas
├── app.py                   # Streamlit web application
└── requirements.txt
```

## Data Validation (Pandera)

[Pandera](https://pandera.readthedocs.io/) enforces schema and data-quality checks before data enters preprocessing or model training in `src/data_validation.py`:

- **Where validation runs:**
  1. **Before and after preprocessing** (`src/preprocessing.py`): validates raw records (`RAW_FOOD_PRICE_SCHEMA`) on load and the engineered modeling dataset (`PROCESSED_FOOD_PRICE_SCHEMA` + `FOOD_PRICE_SCHEMA`) before saving `data/processed/food_price_processed.csv`.
  2. **Before model training** (`src/train.py`): validates `data/processed/food_price_processed.csv` (`validate_processed_data`) before chronological splitting and LightGBM training.
- **Checks enforced:** required columns exist, non-null values, non-empty market/commodity/category/unit/price-type strings, numeric non-negative prices and targets (`>= 0`), valid parseable dates, and no duplicate records on identifying keys. Validation fails loudly with detailed column/row failure messages and never silently drops or alters invalid rows.

## Data Versioning (DVC)

This project uses [DVC](https://dvc.org/) (`3.67.1`) alongside Git:

- **Git vs. DVC:** **Git** versions source code, tests, workflows, and lightweight `.dvc` pointer files (`data/raw/hdx_hapi_food_price_lka.csv.dvc`, `data/processed/food_price_processed.csv.dvc`). **DVC** hashes and versions the actual CSV datasets in `.dvc/cache/` while keeping the large data files out of Git history (via `data/raw/.gitignore` and `data/processed/.gitignore`).
- **Tracked datasets:**
  - `data/raw/hdx_hapi_food_price_lka.csv` (`5.39 MB`)
  - `data/processed/food_price_processed.csv` (`4.83 MB`)
- **DagsHub DVC remote:** Configured in `.dvc/config` pointing to `https://dagshub.com/SharadaAbeywickrama/ML-project-assignment.dvc` (`auth = basic`). Credentials are **never** stored in Git—local credentials live only in gitignored `.dvc/config.local`.
- **Retrieving datasets on a fresh clone:**
  ```bash
  dvc remote modify --local origin user "<your-dagshub-username>"
  dvc remote modify --local origin password "<your-dagshub-token>"
  dvc pull
  ```
- **CI & Streamlit Cloud retrieval:**
  - **GitHub Actions (`.github/workflows/ci.yml`)** reads `DAGSHUB_USER` and `DAGSHUB_TOKEN` from GitHub repository secrets and runs `dvc pull` before running `unittest`.
  - **Streamlit Cloud (`app.py` / `src/predict.py`)** checks if `data/processed/food_price_processed.csv` exists; when unavailable on a fresh deployment container, it automatically loads the bundled `app_data/food_price_processed.csv` copy without requiring DVC authentication at runtime.

## Continuous Integration (GitHub Actions)

The CI workflow in `.github/workflows/ci.yml` runs automatically on every `push` and `pull_request` targeting `main`:

- Sets up Python `3.11` with `pip` dependency caching and installs packages from `requirements.txt`.
- Verifies Python syntax across `app.py`, `src/`, and `tests/`.
- Pulls DVC-tracked datasets from DagsHub using `DAGSHUB_USER` and `DAGSHUB_TOKEN` repository secrets.
- Runs `python -m unittest discover -s tests -v` to verify the 21-feature prediction pipeline, price reconstruction, SHAP additivity, and Pandera data validation checks without retraining models.

## Setup and Run Instructions

1. Install dependencies and pull DVC-tracked datasets:
   ```bash
   pip install -r requirements.txt
   dvc pull
   ```
2. Run dataset inspection:
   ```bash
   python src/data_inspection.py
   ```
   Outputs `reports/data_quality_report.txt`.
3. Run data preprocessing (builds causal 1–3 month lag features and `target_next_month_price` without temporal leakage):
   ```bash
   python src/preprocessing.py
   ```
   Outputs `data/processed/food_price_processed.csv` (`20,583` rows, `23` columns, spanning `2023-09-15` to `2025-08-15`).
4. Train and evaluate the model:
   ```bash
   python src/train.py
   ```
   Saves `models/lightgbm_food_price_model.pkl` and `reports/model_evaluation.txt`.
5. Run SHAP explainability:
   ```bash
   python src/shap_analysis.py
   ```
   Saves `reports/shap_summary.txt` and SHAP plots in `reports/figures/`.
6. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
7. View MLflow experiment tracking dashboard (after running `src/train.py`):
   ```bash
   mlflow ui
   ```
   Open `http://127.0.0.1:5000` in your browser to compare LightGBM and baseline runs.

## Deployment

- **Live application link:** https://ml-project-assignment-2evqnpovqjhj7nbiof7nov.streamlit.app/
- **Streamlit Community Cloud setup:** Connect `SharadaAbeywickrama/ML-project-assignment` (`main` branch, main file `app.py`, Python `3.11`). No DagsHub/DVC secrets are required for deployment because `src/predict.py` automatically falls back to the bundled `app_data/food_price_processed.csv` dataset when the DVC-tracked copy is not present.
