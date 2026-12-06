# Data Card: Sri Lanka Retail Food Prices (Processed Monthly Dataset, 2023–2025)

## Dataset Summary

- **Dataset file:** `food_price_processed.csv` (`app_data/food_price_processed.csv`)
- **Primary source:** [HDX HAPI — Sri Lanka Food Prices](https://data.humdata.org/dataset/hdx-hapi-lka), compiled from [World Food Programme (WFP) Sri Lanka Market Monitoring](https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka) (License: CC BY-IGO).
- **Number of records:** `20,583` rows × `23` columns (zero missing values, zero duplicates).
- **Geographic & commodity coverage:** All 9 Sri Lankan provinces, all 25 districts, 36 standardized retail markets, and 33 retail commodities in `LKR`.
- **Temporal coverage:** Observation dates from `2023-09-15` to `2025-08-15` (built from the dense continuous retail monitoring window `2023-06-15` to `2025-09-15`, using June–August 2023 for initial 3-month lags and September 2025 as the final next-month target).

## Column Descriptions (23 Columns)

| Column | Type | Description |
|---|---|---|
| `date` | string | Observation month start date (`YYYY-MM-DD`, `2023-09-15` to `2025-08-15`) |
| `year` | int | Calendar year (`2023`, `2024`, `2025`) |
| `month` | int | Calendar month (`1`–`12`) |
| `quarter` | int | Calendar quarter (`1`–`4`) |
| `month_sin` | float | Cyclical sine transform of `month` (`sin(2*pi*month/12)`) |
| `month_cos` | float | Cyclical cosine transform of `month` (`cos(2*pi*month/12)`) |
| `admin1_name` | string | Sri Lankan province name (9 provinces) |
| `admin2_name` | string | Sri Lankan district name (25 districts) |
| `market_name` | string | Standardized retail market name (36 markets) |
| `lat` | float | Market latitude |
| `lon` | float | Market longitude |
| `commodity_category` | string | Item group (`vegetables and fruits`, `meat, fish and eggs`, `cereals and tubers`, `pulses and nuts`, `miscellaneous food`, `non-food`) |
| `commodity_name` | string | Monitored retail commodity name (33 commodities) |
| `unit` | string | Pricing unit (`KG`, `Unit`, `L`) |
| `current_price` | float | Retail price in month `t` (`LKR`) |
| `lag_1m` | float | Exact retail price 1 calendar month earlier (`t - 1`) in `LKR` |
| `lag_2m` | float | Exact retail price 2 calendar months earlier (`t - 2`) in `LKR` |
| `lag_3m` | float | Exact retail price 3 calendar months earlier (`t - 3`) in `LKR` |
| `rolling_mean_3m` | float | Causal 3-month rolling mean across `[current_price, lag_1m, lag_2m]` |
| `rolling_std_3m` | float | Causal 3-month population standard deviation (`ddof=0`) |
| `price_diff_1m` | float | 1-month absolute price change (`current_price - lag_1m`) in `LKR` |
| `pct_change_1m` | float | 1-month percentage price change (`(current_price - lag_1m) / lag_1m`) |
| `target_next_month_price` | float | Prediction target: retail price in month `t + 1` (`LKR`) |

## Known Limitations

1. **Short dense history (~2 years):** Pre-June 2023 raw records in HDX HAPI are sparse (especially 2018–2022), so this processed dataset restricts to the continuous monthly retail window starting `2023-06-01`.
2. **Retail-only scope:** Wholesale records (`635` rows in 2020–2021) are excluded; predictions apply strictly to retail markets.
3. **No external macro/weather shocks:** Weather events, import tariffs, and sudden supply shocks are not included as features, causing high month-to-month variance in perishable items (`std` of actual monthly changes is ~107.5 LKR on the test split).
4. **Standardized market names:** Raw naming inconsistencies (`Keppetipola (DEC}`, `Mulaitivu`) were normalized during preprocessing.
