# Weather Trend Forecasting

A complete, reproducible built from the supplied data cleaning, EDA,
time-series forecasting (multiple models + ensemble), advanced analytics
(anomalies, climate, air quality, feature importance, spatial patterns), a
generated report and an interactive dashboard.

## 1. Dataset

**Global Weather Repository** — [Kaggle dataset](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
by *nelgiriyewithana*. A copy is committed at
`data/Global Weather Repository.csv` so the project runs without credentials.

| Property                        | Value                                                              |
| ------------------------------- | ------------------------------------------------------------------ |
| Rows / columns (raw)            | 4,871 × 41                                                        |
| Cities / countries / continents | 197 / 185 / 5                                                      |
| Time span (`last_updated`)    | 2023-08-29 → 2023-09-22 (25 daily snapshots)                      |
| Target                          | `temperature_celsius` (daily mean across cities for forecasting) |
| Secondary variable              | `precip_mm`                                                      |

To re-download from Kaggle (requires a Kaggle account / API token):

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('nelgiriyewithana/global-weather-repository'))"
# copy GlobalWeatherRepository.csv into data/ and rename it to
# "Global Weather Repository.csv" (or pass --data <path> to run_all.py)
```

The loader accepts both the Kaggle column name `lastupdated` and the mirror's
`last_updated`, so either version of the CSV works.

---

## 2. Quick start

Use Python **3.11–3.14** (see note below). From the project root:

```bash
python -m venv .venv314
.venv314\Scripts\activate          # macOS/Linux: source .venv/bin/activate         # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py               # full pipeline (~15 s)
streamlit run dashboard/app.py  # interactive dashboard
pytest -q                       # optional smoke tests
```

Outputs are written to `outputs/`:

```
outputs/
├── REPORT.md                     # full written report
├── cleaned_weather.csv           # analysis-ready panel
├── forecast_next_7_days.csv       # future ensemble forecast
├── figures/                      # 19 PNG visualisations
├── maps/                         # 2 interactive folium maps (HTML)
├── tables/                       # metrics, correlations, importance, etc.
└── *.json                        # machine-readable run summaries
```

---

## 3. Project structure

| Path                    | Purpose                                                                                                                                                                |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`           | Paths, column names, model settings, PM mission text                                                                                                                   |
| `run_all.py`          | One-command orchestrator (6 stages, CLI options)                                                                                                                       |
| `src/data_loader.py`  | Load, parse dates, impute, de-duplicate, cap outliers, standardise, add continent/latitude band, build daily series                                                    |
| `src/eda.py`          | Basic EDA: distributions, daily temperature/precipitation, correlations, conditions, latitude                                                                          |
| `src/forecasting.py`  | Naive / seasonal naive / moving average / Holt / ARIMA / Linear Regression / Random Forest / Gradient Boosting + two ensembles, chronological backtest, 7-day forecast |
| `src/anomaly.py`      | Z-score + IQR + Isolation Forest anomaly detection and characterisation                                                                                                |
| `src/advanced.py`     | Climate trends, air-quality/weather relationships, dual feature importance, spatial maps, continent/country patterns                                                   |
| `src/report.py`       | Assembles `outputs/REPORT.md` from the generated artifacts                                                                                                           |
| `dashboard/app.py`    | Streamlit dashboard with PM mission, figures, tables and maps                                                                                                          |
| `tests/test_smoke.py` | Quick contract tests for the data and metrics layers                                                                                                                   |

---

## 4. Methodology

### 4.1 Cleaning & preprocessing

- Normalise `lastupdated`/`last_updated` to a real datetime; drop rows missing
  critical fields (none in this dataset).
- Drop exact duplicates (none found) and redundant imperial-unit columns
  (`temperature_fahrenheit`, `wind_mph`, etc.) to avoid double-counting.
- Median/mode imputation for any remaining missing values (defensive: raw file
  has none).
- Winsorise numeric weather/AQ columns at the 1st/99th percentile — **874
  values capped** — instead of deleting rows, preserving the balanced panel.
- Standardise 22 numeric modelling features with `StandardScaler` (original
  units retained for reporting).
- Map countries to continents via `country_converter` (with manual aliases)
  and assign latitude bands.

### 4.2 Basic EDA & forecasting

- Visualise temperature/precipitation distributions, correlation heatmap,
  daily global aggregates, sky conditions and weekday patterns.
- Aggregate the panel into one **daily mean temperature series** and hold out
  the last 5 days (2023-09-18 → 2023-09-22). Every model is trained only on
  earlier days and evaluated on exactly the same window using MAE, RMSE, MAPE,
  R² and MASE.
- Lag/rolling/calendar features feed the ML regressors; statistical models use
  the raw daily series. Multi-step predictions are recursive.

### 4.3 Advanced analytics

- **Anomalies:** intersection of Isolation Forest with z-score/IQR flags gives
  98 high-confidence anomalies (2.01% of rows).
- **Climate:** per-city OLS temperature slopes over the 25-day window plus
  continent/latitude-band comparisons (short-window signals, not long-term
  climate conclusions).
- **Environment:** AQ-vs-weather correlation heatmap and a Random Forest
  predicting PM2.5 from weather (R² = 0.652).
- **Feature importance:** Random Forest impurity importance and permutation
  importance (Δ MAE) on a held-out 20% of cities/observations.
- **Spatial:** static temperature scatter plus two interactive folium maps,
  continent/country summaries and latitude-band analysis.

### 4.4 Ensemble

Two ensembles are benchmarked: a simple mean of the statistical/ML forecasts
and an **inverse-RMSE weighted** ensemble whose weights are learned on an
inner validation window that precedes the final holdout (no test leakage).
Both are compared against every individual model in `forecast_metrics.csv`.

---

## 5. Headline results

| Metric                    | Result                                                                   |
| ------------------------- | ------------------------------------------------------------------------ |
| Best backtested model     | Moving Average (3d) — RMSE **0.763 °C**, MAE **0.433 °C** |
| Best ensemble             | Validation-weighted — RMSE **0.883 °C**                          |
| 7-day ensemble forecast   | 2023-09-23 → 2023-09-29, mean ≈ **22.1 °C**                     |
| Temp relationships        | latitude r = -0.23, humidity r = -0.22 (see report)                      |
| High-confidence anomalies | 98 rows (2.01%), e.g. Santiago, Chile                                    |
| Warmest / coolest country | Kuwait (34.3 °C) / Iceland (9.1 °C)                                    |
| Top temperature drivers   | latitude (RF), precipitation (permutation)                               |
| Strongest AQ association  | Ozone ~ humidity, r = -0.36                                              |
| Highest PM2.5 continent   | Asia                                                                     |

Full tables, figures and caveats are in `outputs/REPORT.md`.

---

## 6. Brief → implementation map

| Assessment requirement                                           | Where it is covered                                                                      |
| ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Handle missing values, outliers, normalise                       | `src/data_loader.py`, `outputs/REPORT.md` §3                                        |
| Basic EDA, trends, correlations, patterns                        | `src/eda.py`, `outputs/REPORT.md` §4                                                |
| Temperature & precipitation visualisations                       | `figures/eda_02_*.png`, `figures/eda_03_*.png`                                       |
| Basic forecasting model + multiple metrics using `lastupdated` | `src/forecasting.py`, `tables/forecast_metrics.csv`                                  |
| Advanced EDA / anomaly detection                                 | `src/anomaly.py`, `figures/anomaly_*.png`                                            |
| Multiple models + ensemble                                       | `src/forecasting.py`, `tables/forecast_metrics.csv`, `tables/ensemble_weights.csv` |
| Climate analysis                                                 | `src/advanced.py::_climate_analysis`, `tables/climate_city_trends.csv`               |
| Environmental impact / air quality                               | `src/advanced.py::_environmental_analysis`, `figures/advanced_02_*.png`              |
| Feature importance (multiple techniques)                         | `src/advanced.py::_feature_importance`, `figures/advanced_04_*.png`                  |
| Spatial + geographical patterns                                  | `src/advanced.py::_spatial_analysis`, `maps/*.html`                                  |
| Report + explanation                                             | `outputs/REPORT.md`, this README                                                       |
| Dashboard with PM mission                                        | `dashboard/app.py`                                                                     |
| Requirements file / cloneable repo                               | `requirements.txt`, `.gitignore`                                                     |

---

## 7. Limitations

- The dataset covers only 25 days in one season; "climate" results are short
  trend signals for method demonstration, not multi-year climate claims.
- City observations were taken at different local times, so daily aggregates
  mix local hours; aggregate conclusions are more reliable than single-city
  ones.
- 25 daily points rule out data-hungry deep learning; interpretable models and
  a strict chronological holdout were chosen deliberately.
- AQ/weather associations are observational and confounded by geography,
  traffic and season.
