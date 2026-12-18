# Weather Trend Forecasting - Tech Assessment Report

## 1. Executive summary

- Analysed **4871 observations** from **197 cities** in **185 countries** (2023-08-29 to 2023-09-22).
- Global daily mean temperature: **22.54 °C**; mean precipitation: **0.14 mm**.
- Best backtested forecaster: **Moving Average (3d)** (RMSE **0.7629 °C**, MAE **0.4326 °C**, MAPE **2.0615%**, R² **-0.4739**).
- Ensemble forecast for 2023-09-23 to 2023-09-29: mean **21.97 °C** across 10 evaluated models.
- High-confidence anomalies: **98 rows (2.01%)**; strongest example: Santiago, Chile on 2023-08-29.
- Strongest air-quality/weather association: **air_quality_Ozone ~ humidity** (r = -0.359).

## 2. Assessment requirements coverage

| Requirement (brief)                                     | Implementation                                                                              | Evidence                                                                                           |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Handle missing values, outliers, normalise              | `src/data_loader.py`: median/mode imputation, 1st-99th percentile capping, StandardScaler | `cleaning_report.json`, `figures/eda_01_data_quality.png`                                      |
| Basic EDA: trends, correlations, patterns               | `src/eda.py`                                                                              | `tables/correlation_matrix.csv`, `figures/eda_0*.png`                                          |
| Temperature & precipitation visualisations              | `src/eda.py`                                                                              | `figures/eda_02_distributions.png`, `figures/eda_03_daily_temperature_precipitation.png`       |
| Basic forecasting model + metrics using `lastupdated` | `src/forecasting.py`: Naive, Seasonal Naive, Moving Average, Holt, ARIMA, ML regressors   | `tables/forecast_metrics.csv`                                                                    |
| Advanced EDA: anomaly detection                         | `src/anomaly.py`: z-score + IQR + Isolation Forest                                        | `tables/anomaly_summary.csv`, `figures/anomaly_0*.png`                                         |
| Multiple forecasting models + ensemble                  | `src/forecasting.py`                                                                      | `tables/forecast_backtest_predictions.csv`, `figures/forecast_0*.png`                          |
| Climate analysis (regional / long-window signals)       | `src/advanced.py::_climate_analysis`                                                      | `tables/climate_city_trends.csv`, `figures/advanced_01_climate_trends.png`                     |
| Environmental impact (air quality vs weather)           | `src/advanced.py::_environmental_analysis`                                                | `tables/environment_aq_weather_correlation.csv`, `figures/advanced_02_air_quality_heatmap.png` |
| Feature importance (multiple techniques)                | `src/advanced.py::_feature_importance`                                                    | `tables/feature_importance_temperature.csv`, `figures/advanced_04_feature_importance.png`      |
| Spatial analysis + geographical patterns                | `src/advanced.py::_spatial_analysis`, `_geographical_patterns`                          | `maps/*.html`, `figures/advanced_0[56]*.png`                                                   |
| Report / documentation / dashboard                      | `src/report.py`, `dashboard/app.py`, `README.md`                                      | `REPORT.md`, Streamlit app                                                                       |

## 3. Data cleaning and preprocessing

- Rows before: 4871; after: 4871.
- Duplicate rows removed: 0.
- Values capped at 1st/99th percentile: 874.
- Redundant imperial-unit columns removed: temperature_fahrenheit, feels_like_fahrenheit, wind_mph, gust_mph, precip_in, pressure_in, visibility_miles.
- Normalisation: StandardScaler (z-score) on 22 numeric features.

**Data quality before and after cleaning**

![Data quality before and after cleaning](figures/eda_01_data_quality.png)

## 4. Exploratory data analysis (basic)

Temperature is moderately related to latitude (r = -0.228) and humidity (r = -0.217). The daily panel shows a stable temperature band with precipitation spikes on individual days.

**Temperature and precipitation distributions**

![Temperature and precipitation distributions](figures/eda_02_distributions.png)

**Global daily temperature and precipitation**

![Global daily temperature and precipitation](figures/eda_03_daily_temperature_precipitation.png)

**Correlation heatmap**

![Correlation heatmap](figures/eda_04_correlation_heatmap.png)

**Conditions and weekly pattern**

![Conditions and weekly pattern](figures/eda_05_conditions_weekday.png)

**Latitude vs temperature**

![Latitude vs temperature](figures/eda_06_latitude_temperature.png)

## 5. Forecasting

Backtest window: 2023-09-18 to 2023-09-22. All models were trained on earlier days and evaluated on the same held-out days. Two ensembles were benchmarked: an unweighted mean of the statistical/ML models and an inverse-RMSE weighted ensemble with weights learned on a separate pre-holdout validation window (members: Naive (last value), Seasonal Naive (lag 7), Moving Average (3d), Linear Regression, Random Forest, Gradient Boosting, Holt Exponential Smoothing).

| Model                          |    MAE |   RMSE |   MAPE |     R² |   MASE |
| ------------------------------ | -----: | -----: | -----: | ------: | -----: |
| Moving Average (3d)            | 0.4326 | 0.7629 | 2.0615 | -0.4739 | 0.5533 |
| Naive (last value)             | 0.4821 | 0.7921 | 2.2877 | -0.5886 | 0.6166 |
| Holt Exponential Smoothing     | 0.5477 | 0.8331 | 2.5868 | -0.7574 | 0.7004 |
| Ensemble (validation-weighted) | 0.5828 | 0.8834 | 2.7469 | -0.9764 | 0.7454 |
| ARIMA(0, 0, 1)                 | 0.6233 | 0.8843 | 2.9323 | -0.9804 | 0.7972 |
| Random Forest                  | 0.5057 | 0.9198 | 2.4142 | -1.1424 | 0.6468 |
| Gradient Boosting              | 0.5069 | 0.9661 | 2.4274 | -1.3633 | 0.6483 |
| Ensemble (mean of models)      | 0.7315 | 1.0986 | 3.4489 | -2.0564 | 0.9355 |
| Seasonal Naive (lag 7)         | 1.4271 | 1.8492 | 6.5283 | -7.6597 | 1.8252 |
| Linear Regression              |  1.815 | 2.2282 | 8.4203 | -11.573 | 2.3213 |

**Observed vs forecast for every model**

![Observed vs forecast for every model](figures/forecast_01_model_comparison.png)

**RMSE ranking**

![RMSE ranking](figures/forecast_02_rmse_ranking.png)

**Residuals of the best model**

![Residuals of the best model](figures/forecast_03_residuals.png)

**Seven-day ensemble forecast**

![Seven-day ensemble forecast](figures/forecast_04_future_ensemble.png)

**Next 7 days (ensemble):**

| date       | Naive (last value) | Seasonal Naive (lag 7) | Moving Average (3d) | Linear Regression | Random Forest | Gradient Boosting | Holt Exponential Smoothing | ARIMA(0, 0, 0) | ensemble_forecast_c | ensemble_std_c | lower_95pct_c | upper_95pct_c |
| ---------- | ------------------ | ---------------------- | ------------------- | ----------------- | ------------- | ----------------- | -------------------------- | -------------- | ------------------- | -------------- | ------------- | ------------- |
| 2023-09-23 | 20.665             | 22.339                 | 21.72               | 22.25             | 23.011        | 24.988            | 22.295                     | 22.446         | 22.513              | 1.228          | 20.107        | 24.919        |
| 2023-09-24 | 20.665             | 22.398                 | 21.72               | 21.847            | 22.591        | 20.912            | 22.294                     | 22.446         | 21.765              | 0.688          | 20.417        | 23.113        |
| 2023-09-25 | 20.665             | 22.127                 | 21.72               | 19.624            | 22.658        | 22.695            | 22.294                     | 22.446         | 22.031              | 1.057          | 19.959        | 24.103        |
| 2023-09-26 | 20.665             | 22.296                 | 21.72               | 20.194            | 22.101        | 20.424            | 22.293                     | 22.446         | 21.583              | 0.857          | 19.903        | 23.262        |
| 2023-09-27 | 20.665             | 22.222                 | 21.72               | 20.559            | 22.364        | 25.115            | 22.293                     | 22.446         | 22.406              | 1.403          | 19.655        | 25.156        |
| 2023-09-28 | 20.665             | 22.272                 | 21.72               | 19.847            | 21.98         | 20.854            | 22.293                     | 22.446         | 21.631              | 0.865          | 19.935        | 23.327        |
| 2023-09-29 | 20.665             | 20.665                 | 21.72               | 19.222            | 23.029        | 22.67             | 22.292                     | 22.446         | 21.84               | 1.251          | 19.388        | 24.292        |

## 6. Advanced analyses

### 6.1 Anomaly detection

| method                      | n_flagged | pct_of_rows |
| --------------------------- | --------- | ----------- |
| Z-score (\|z\| > 3)         | 741       | 15.21       |
| IQR (1.5 x IQR)             | 2679      | 55.0        |
| Isolation Forest (2%)       | 98        | 2.01        |
| Consensus (high confidence) | 98        | 2.01        |

**Anomaly flags and regional rates**

![Anomaly flags and regional rates](figures/anomaly_01_detection.png)

**PM2.5 outliers by continent**

![PM2.5 outliers by continent](figures/anomaly_02_pm25_outliers.png)

### 6.2 Climate patterns and regional variation

- 197 cities were trend-fitted; median slope 0.0037 °C/day (103 warming, 94 cooling).
- Warmest country: Kuwait (34.28 °C); coolest: Iceland (9.14 °C).
- Fastest warming: Buenos Aires (+0.299 °C/day); strongest cooling: Lviv (-1.180 °C/day).

**Regional climate trends and latitude bands**

![Regional climate trends and latitude bands](figures/advanced_01_climate_trends.png)

### 6.3 Environmental impact

- Strongest correlation: air_quality_Ozone ~ humidity (r = -0.359).
- Random Forest predicting PM2.5 from weather: R² = 0.652, MAE = 10.223; leading driver: longitude.

| air_quality_metric           | temperature_celsius | humidity | wind_kph | precip_mm | pressure_mb | cloud  | visibility_km |
| ---------------------------- | ------------------- | -------- | -------- | --------- | ----------- | ------ | ------------- |
| air_quality_Carbon_Monoxide  | 0.014               | 0.061    | -0.156   | 0.007     | -0.028      | 0.001  | -0.157        |
| air_quality_Ozone            | 0.153               | -0.359   | 0.222    | -0.091    | -0.096      | -0.12  | 0.03          |
| air_quality_Nitrogen_dioxide | -0.028              | -0.052   | -0.192   | -0.044    | -0.035      | -0.116 | -0.119        |
| air_quality_Sulphur_dioxide  | 0.06                | -0.097   | -0.109   | 0.001     | -0.08       | -0.059 | -0.114        |
| air_quality_PM2.5            | 0.049               | -0.008   | -0.168   | -0.056    | -0.092      | -0.102 | -0.193        |
| air_quality_PM10             | 0.122               | -0.107   | -0.129   | -0.074    | -0.146      | -0.139 | -0.18         |
| air_quality_us-epa-index     | 0.09                | -0.064   | -0.187   | -0.065    | -0.134      | -0.138 | -0.176        |
| air_quality_gb-defra-index   | 0.088               | -0.05    | -0.18    | -0.057    | -0.145      | -0.113 | -0.174        |

**Air quality / weather correlation heatmap**

![Air quality / weather correlation heatmap](figures/advanced_02_air_quality_heatmap.png)

**PM2.5 vs wind and humidity**

![PM2.5 vs wind and humidity](figures/advanced_03_pm25_scatter.png)

### 6.4 Feature importance

- Random Forest top feature: latitude; permutation-importance top feature: precip_mm (model R² = 0.907).

| feature                     | rf_importance | permutation_importance_mae |
| --------------------------- | ------------- | -------------------------- |
| latitude                    | 0.53213       | -2.9509                    |
| pressure_mb                 | 0.15679       | -1.47471                   |
| uv_index                    | 0.08084       | -0.64781                   |
| longitude                   | 0.06707       | -0.72982                   |
| humidity                    | 0.05112       | -0.52521                   |
| air_quality_PM2.5           | 0.01686       | -0.07256                   |
| air_quality_Carbon_Monoxide | 0.01427       | -0.05654                   |
| gust_kph                    | 0.0133        | -0.0803                    |
| air_quality_Sulphur_dioxide | 0.01164       | -0.06302                   |
| air_quality_Ozone           | 0.01108       | -0.05181                   |

**Feature importance: two techniques**

![Feature importance: two techniques](figures/advanced_04_feature_importance.png)

### 6.5 Spatial and geographical patterns

- Warmest continent: Americas; highest PM2.5: Asia.

**Global temperature map**

![Global temperature map](figures/advanced_05_spatial_temperature.png)

**Continent comparison**

![Continent comparison](figures/advanced_06_continent_comparison.png)

Interactive maps: [temperature](maps/interactive_temperature_map.html), [PM2.5](maps/interactive_pm25_map.html).

## 7. Insights and limitations

- The dataset spans only 25 days in late August/September 2023, so 'long-term climate' results are short-window trend signals, not multi-decade climate conclusions. They are useful for regional comparison and demonstration of method, not for climate policy.
- Observations are city snapshots taken at different local hours, so the daily aggregate mixes local times. Results are robust at the aggregate level but individual-city forecasts should be interpreted cautiously.
- With 25 daily points, deep-learning forecasters would overfit; the model set deliberately favours interpretable statistical and tree-based methods and validates them on a true chronological holdout.
- Correlation analyses are observational: air-quality/weather relationships are confounded by geography, traffic, season and measurement location.

## 8. Reproducibility

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
streamlit run dashboard/app.py
```

See `README.md` for the full methodology, folder structure and submission notes.
