"""Generate the required Markdown report from pipeline artifacts."""

from __future__ import annotations

import json

import pandas as pd

from config import (
    OUTPUT_DIR,
    PM_MISSION,
    PM_MISSION_EXTRA,
    PM_MISSION_SOURCE,
    REPORT_MD,
    TABLES_DIR,
)
from src.utils import ensure_dirs


def _read_json(name: str) -> dict:
    path = OUTPUT_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _read_csv(name: str, *, root: bool = False) -> pd.DataFrame | None:
    path = (OUTPUT_DIR if root else TABLES_DIR) / name
    return pd.read_csv(path) if path.exists() else None


def _table(frame: pd.DataFrame | None, max_rows: int | None = None) -> str:
    if frame is None or frame.empty:
        return "_No data available (run `python run_all.py` first)._"
    shown = frame.head(max_rows) if max_rows else frame
    header = "| " + " | ".join(str(c).replace("|", "\\|") for c in shown.columns) + " |"
    divider = "| " + " | ".join("---" for _ in shown.columns) + " |"
    rows = [
        "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
        for row in shown.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider] + rows)


def _image(caption: str, relative_path: str) -> str:
    return f"**{caption}**\n\n![{caption}]({relative_path})\n"


def build_report() -> str:
    ensure_dirs()
    cleaning = _read_json("cleaning_report.json")
    eda_summary = _read_json("eda_summary.json")
    forecast = _read_json("forecast_summary.json")
    anomaly = _read_json("anomaly_summary.json")
    advanced = _read_json("advanced_findings.json")

    metrics = _read_csv("forecast_metrics.csv")
    future = _read_csv("forecast_next_7_days.csv", root=True)
    anomaly_counts = _read_csv("anomaly_summary.csv")
    importance = _read_csv("feature_importance_temperature.csv")
    aq_corr = _read_csv("environment_aq_weather_correlation.csv")

    best = metrics.iloc[0].to_dict() if metrics is not None and not metrics.empty else {}
    climate = advanced.get("climate", {})
    environment = advanced.get("environment", {})
    importance_summary = advanced.get("importance", {})
    geography = advanced.get("geography", {})

    lines: list[str] = []
    add = lines.append

    add("# Weather Trend Forecasting - Tech Assessment Report\n")
    add("> **PM Accelerator mission**  \n")
    add(f"> {PM_MISSION}  \n")
    add(f"> {PM_MISSION_EXTRA}  \n")
    add(f"> Source: [PM Accelerator - About Us]({PM_MISSION_SOURCE})\n")

    add("## 1. Executive summary\n")
    add(f"- Analysed **{cleaning.get('rows_clean', '?')} observations** from "
        f"**{cleaning.get('locations', '?')} cities** in "
        f"**{cleaning.get('countries', '?')} countries** "
        f"({cleaning.get('date_min', '?')} to {cleaning.get('date_max', '?')}).\n")
    add(f"- Global daily mean temperature: **{eda_summary.get('mean_temperature', '?')} °C**; "
        f"mean precipitation: **{eda_summary.get('mean_precipitation', '?')} mm**.\n")
    if best:
        add(f"- Best backtested forecaster: **{best.get('model')}** "
            f"(RMSE **{best.get('RMSE')} °C**, MAE **{best.get('MAE')} °C**, "
            f"MAPE **{best.get('MAPE')}%**, R² **{best.get('R2')}**).\n")
    if forecast:
        add(f"- Ensemble forecast for {forecast.get('forecast_start')} to "
            f"{forecast.get('forecast_end')}: mean **{round(forecast.get('forecast_mean', 0), 2)} °C** "
            f"across {forecast.get('n_models', '?')} evaluated models.\n")
    if anomaly:
        add(f"- High-confidence anomalies: **{anomaly.get('consensus_n')} rows "
            f"({anomaly.get('consensus_pct')}%)**; strongest example: "
            f"{anomaly.get('top_anomaly')}.\n")
    if environment:
        add(f"- Strongest air-quality/weather association: "
            f"**{environment.get('strongest_pair')}** (r = {environment.get('strongest_r')}).\n")
    add("")

    add("## 2. Assessment requirements coverage\n")
    add("| Requirement (brief) | Implementation | Evidence |\n| --- | --- | --- |")
    add("| Handle missing values, outliers, normalise | `src/data_loader.py`: median/mode imputation, 1st-99th percentile capping, StandardScaler | `cleaning_report.json`, `figures/eda_01_data_quality.png` |")
    add("| Basic EDA: trends, correlations, patterns | `src/eda.py` | `tables/correlation_matrix.csv`, `figures/eda_0*.png` |")
    add("| Temperature & precipitation visualisations | `src/eda.py` | `figures/eda_02_distributions.png`, `figures/eda_03_daily_temperature_precipitation.png` |")
    add("| Basic forecasting model + metrics using `lastupdated` | `src/forecasting.py`: Naive, Seasonal Naive, Moving Average, Holt, ARIMA, ML regressors | `tables/forecast_metrics.csv` |")
    add("| Advanced EDA: anomaly detection | `src/anomaly.py`: z-score + IQR + Isolation Forest | `tables/anomaly_summary.csv`, `figures/anomaly_0*.png` |")
    add("| Multiple forecasting models + ensemble | `src/forecasting.py` | `tables/forecast_backtest_predictions.csv`, `figures/forecast_0*.png` |")
    add("| Climate analysis (regional / long-window signals) | `src/advanced.py::_climate_analysis` | `tables/climate_city_trends.csv`, `figures/advanced_01_climate_trends.png` |")
    add("| Environmental impact (air quality vs weather) | `src/advanced.py::_environmental_analysis` | `tables/environment_aq_weather_correlation.csv`, `figures/advanced_02_air_quality_heatmap.png` |")
    add("| Feature importance (multiple techniques) | `src/advanced.py::_feature_importance` | `tables/feature_importance_temperature.csv`, `figures/advanced_04_feature_importance.png` |")
    add("| Spatial analysis + geographical patterns | `src/advanced.py::_spatial_analysis`, `_geographical_patterns` | `maps/*.html`, `figures/advanced_0[56]*.png` |")
    add("| Report / documentation / dashboard | `src/report.py`, `dashboard/app.py`, `README.md` | `REPORT.md`, Streamlit app |\n")

    add("## 3. Data cleaning and preprocessing\n")
    add(f"- Rows before: {cleaning.get('rows_raw', '?')}; after: {cleaning.get('rows_clean', '?')}.\n")
    add(f"- Duplicate rows removed: {cleaning.get('duplicate_rows_removed', '?')}.\n")
    add(f"- Values capped at 1st/99th percentile: {cleaning.get('total_values_capped', '?')}.\n")
    add(f"- Redundant imperial-unit columns removed: "
        f"{', '.join(cleaning.get('redundant_columns_removed', [])) or 'none'}.\n")
    add(f"- Normalisation: {cleaning.get('normalization_method', '?')} on "
        f"{cleaning.get('normalized_features', '?')} numeric features.\n")
    add("")
    add(_image("Data quality before and after cleaning", "figures/eda_01_data_quality.png"))

    add("## 4. Exploratory data analysis (basic)\n")
    add(f"Temperature is moderately related to latitude (r = "
        f"{eda_summary.get('temp_latitude_corr', '?')}) and humidity (r = "
        f"{eda_summary.get('temp_humidity_corr', '?')}). "
        "The daily panel shows a stable temperature band with precipitation spikes on "
        "individual days.\n")
    add(_image("Temperature and precipitation distributions", "figures/eda_02_distributions.png"))
    add(_image("Global daily temperature and precipitation", "figures/eda_03_daily_temperature_precipitation.png"))
    add(_image("Correlation heatmap", "figures/eda_04_correlation_heatmap.png"))
    add(_image("Conditions and weekly pattern", "figures/eda_05_conditions_weekday.png"))
    add(_image("Latitude vs temperature", "figures/eda_06_latitude_temperature.png"))

    add("## 5. Forecasting (basic + advanced)\n")
    add(f"Backtest window: {forecast.get('test_window', '?')}. "
        f"All models were trained on earlier days and evaluated on the same held-out days. "
        f"Two ensembles were benchmarked: an unweighted mean of the statistical/ML models "
        f"and an inverse-RMSE weighted ensemble with weights learned on a separate "
        f"pre-holdout validation window (members: "
        f"{', '.join(forecast.get('ensemble_members', []))}).\n")
    add("| Model | MAE | RMSE | MAPE | R² | MASE |\n| --- | ---: | ---: | ---: | ---: | ---: |\n")
    if metrics is not None:
        for row in metrics.itertuples(index=False, name=None):
            add("| " + " | ".join(str(v) for v in row) + " |")
    add("")
    add(_image("Observed vs forecast for every model", "figures/forecast_01_model_comparison.png"))
    add(_image("RMSE ranking", "figures/forecast_02_rmse_ranking.png"))
    add(_image("Residuals of the best model", "figures/forecast_03_residuals.png"))
    add(_image("Seven-day ensemble forecast", "figures/forecast_04_future_ensemble.png"))
    add("**Next 7 days (ensemble):**\n")
    add(_table(future, max_rows=7))
    add("")

    add("## 6. Advanced analyses\n")
    add("### 6.1 Anomaly detection\n")
    add(_table(anomaly_counts))
    add("")
    add(_image("Anomaly flags and regional rates", "figures/anomaly_01_detection.png"))
    add(_image("PM2.5 outliers by continent", "figures/anomaly_02_pm25_outliers.png"))

    add("### 6.2 Climate patterns and regional variation\n")
    add(f"- {climate.get('n_cities_trended', '?')} cities were trend-fitted; "
        f"median slope {climate.get('median_slope', '?')} °C/day "
        f"({climate.get('warming_cities', '?')} warming, "
        f"{climate.get('cooling_cities', '?')} cooling).\n")
    add(f"- Warmest country: {climate.get('warmest_country', '?')}; "
        f"coolest: {climate.get('coolest_country', '?')}.\n")
    add(f"- Fastest warming: {climate.get('fastest_warming', '?')}; "
        f"strongest cooling: {climate.get('strongest_cooling', '?')}.\n")
    add(_image("Regional climate trends and latitude bands", "figures/advanced_01_climate_trends.png"))

    add("### 6.3 Environmental impact\n")
    add(f"- Strongest correlation: {environment.get('strongest_pair', '?')} "
        f"(r = {environment.get('strongest_r', '?')}).\n")
    add(f"- Random Forest predicting PM2.5 from weather: R² = "
        f"{environment.get('pm25_model_r2', '?')}, MAE = "
        f"{environment.get('pm25_model_mae', '?')}; leading driver: "
        f"{environment.get('top_pm25_driver', '?')}.\n")
    add(_table(aq_corr, max_rows=8))
    add("")
    add(_image("Air quality / weather correlation heatmap", "figures/advanced_02_air_quality_heatmap.png"))
    add(_image("PM2.5 vs wind and humidity", "figures/advanced_03_pm25_scatter.png"))

    add("### 6.4 Feature importance\n")
    add(f"- Random Forest top feature: {importance_summary.get('top_rf', '?')}; "
        f"permutation-importance top feature: "
        f"{importance_summary.get('top_permutation', '?')} "
        f"(model R² = {importance_summary.get('model_r2', '?')}).\n")
    add(_table(importance, max_rows=10))
    add("")
    add(_image("Feature importance: two techniques", "figures/advanced_04_feature_importance.png"))

    add("### 6.5 Spatial and geographical patterns\n")
    add(f"- Warmest continent: {geography.get('warmest_continent', '?')}; "
        f"highest PM2.5: {geography.get('highest_pm25_continent', '?')}.\n")
    add(_image("Global temperature map", "figures/advanced_05_spatial_temperature.png"))
    add(_image("Continent comparison", "figures/advanced_06_continent_comparison.png"))
    add("Interactive maps: [temperature](maps/interactive_temperature_map.html), "
        "[PM2.5](maps/interactive_pm25_map.html).\n")

    add("## 7. Insights and limitations\n")
    add("- The dataset spans only 25 days in late August/September 2023, so "
        "'long-term climate' results are short-window trend signals, not multi-decade "
        "climate conclusions. They are useful for regional comparison and demonstration "
        "of method, not for climate policy.\n")
    add("- Observations are city snapshots taken at different local hours, so the daily "
        "aggregate mixes local times. Results are robust at the aggregate level but "
        "individual-city forecasts should be interpreted cautiously.\n")
    add("- With 25 daily points, deep-learning forecasters would overfit; the model set "
        "deliberately favours interpretable statistical and tree-based methods and "
        "validates them on a true chronological holdout.\n")
    add("- Correlation analyses are observational: air-quality/weather relationships "
        "are confounded by geography, traffic, season and measurement location.\n")

    add("## 8. Reproducibility\n")
    add("```bash\npython -m venv .venv\n.venv\\Scripts\\activate\npip install -r requirements.txt\npython run_all.py\nstreamlit run dashboard/app.py\n```\n")
    add("See `README.md` for the full methodology, folder structure and submission notes.\n")

    report = "\n".join(lines)
    REPORT_MD.write_text(report, encoding="utf-8")
    return str(REPORT_MD)
