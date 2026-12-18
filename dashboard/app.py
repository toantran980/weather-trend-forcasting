"""Streamlit dashboard for the weather trend forecasting assessment.

Run from the project root:  streamlit run dashboard/app.py
The dashboard reads the artifacts produced by ``python run_all.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html

# Allow `streamlit run dashboard/app.py` from any working directory.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    OUTPUT_DIR,
    PM_MISSION,
    PM_MISSION_EXTRA,
    PM_MISSION_SOURCE,
)

st.set_page_config(page_title="Weather Trend Forecasting", page_icon="🌦️", layout="wide")


def read_json(name: str) -> dict:
    path = OUTPUT_DIR / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(name: str, *, root: bool = False) -> pd.DataFrame | None:
    path = (OUTPUT_DIR if root else OUTPUT_DIR / "tables") / name
    return pd.read_csv(path) if path.exists() else None


def picture(caption: str, name: str) -> None:
    path = OUTPUT_DIR / "figures" / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure not generated yet: {name}")


def map_view(name: str, height: int = 460) -> None:
    path = OUTPUT_DIR / "maps" / name
    if path.exists():
        html(path.read_text(encoding="utf-8"), height=height, scrolling=True)
    else:
        st.info(f"Map not generated yet: {name}")


st.sidebar.title("🌦️ Weather Analytics")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "EDA", "Forecasting", "Anomalies", "Advanced analyses", "PM Accelerator mission"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(f"> {PM_MISSION}\n>\n> [Source]({PM_MISSION_SOURCE})")

cleaning = read_json("cleaning_report.json")
eda = read_json("eda_summary.json")
forecast = read_json("forecast_summary.json")
anomalies = read_json("anomaly_summary.json")
advanced = read_json("advanced_findings.json")

st.title("Weather Trend Forecasting")
st.caption(
    "Global Weather Repository - data cleaning, EDA, multi-model forecasting and "
    "advanced climate / air-quality analytics"
)

if page == "Overview":
    st.info(f"**PM Accelerator mission:** {PM_MISSION}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", cleaning.get("rows_clean", "-"))
    c2.metric("Cities", cleaning.get("locations", "-"))
    c3.metric("Countries", cleaning.get("countries", "-"))
    c4.metric("Days", eda.get("days", "-"))
    c1.metric("Mean temp", f"{eda.get('mean_temperature', '-')} °C")
    c2.metric("Mean precip", f"{eda.get('mean_precipitation', '-')} mm")
    c3.metric("Best model", forecast.get("best_model", "-"))
    c4.metric("Best RMSE", f"{forecast.get('best_rmse', '-')} °C")
    st.subheader("Daily temperature and precipitation")
    picture("Global daily aggregates", "eda_03_daily_temperature_precipitation.png")
    st.write("Select a section in the sidebar to explore cleaning, EDA, models and advanced analyses.")

elif page == "EDA":
    st.subheader("Exploratory data analysis")
    picture("Data quality", "eda_01_data_quality.png")
    picture("Distributions by continent", "eda_02_distributions.png")
    picture("Daily temperature and precipitation", "eda_03_daily_temperature_precipitation.png")
    picture("Correlation heatmap", "eda_04_correlation_heatmap.png")
    picture("Conditions and weekday effects", "eda_05_conditions_weekday.png")
    picture("Latitude vs temperature", "eda_06_latitude_temperature.png")
    corr = read_table("correlation_matrix.csv")
    if corr is not None:
        with st.expander("Correlation matrix"):
            st.dataframe(corr, use_container_width=True)

elif page == "Forecasting":
    st.subheader("Forecasting backtest")
    st.write(
        f"Holdout: {forecast.get('test_window', 'n/a')} | "
        f"Best model: **{forecast.get('best_model', 'n/a')}** | "
        f"Ensemble members: {', '.join(forecast.get('ensemble_members', []))}"
    )
    picture("Observed vs predicted", "forecast_01_model_comparison.png")
    picture("Model ranking", "forecast_02_rmse_ranking.png")
    picture("Residuals", "forecast_03_residuals.png")
    picture("Future ensemble forecast", "forecast_04_future_ensemble.png")
    metrics = read_table("forecast_metrics.csv")
    if metrics is not None:
        st.dataframe(metrics, use_container_width=True)
    future = read_table("forecast_next_7_days.csv", root=True)
    if future is not None:
        st.subheader("Next 7 days")
        st.dataframe(future, use_container_width=True)
        st.download_button(
            "Download forecast CSV",
            future.to_csv(index=False).encode("utf-8"),
            file_name="forecast_next_7_days.csv",
            mime="text/csv",
        )

elif page == "Anomalies":
    st.subheader("Anomaly detection (z-score + IQR + Isolation Forest)")
    for key, value in anomalies.get("counts", {}).items():
        st.metric(key, value)
    picture("Anomaly flags and regional rates", "anomaly_01_detection.png")
    picture("PM2.5 outliers", "anomaly_02_pm25_outliers.png")
    examples = read_table("anomaly_examples.csv")
    if examples is not None:
        st.dataframe(examples.head(30), use_container_width=True)

elif page == "Advanced analyses":
    st.subheader("Advanced analytics")
    tab1, tab2, tab3, tab4 = st.tabs(["Climate", "Environment", "Importance", "Spatial"])
    with tab1:
        picture("Climate trends", "advanced_01_climate_trends.png")
        trends = read_table("climate_city_trends.csv")
        if trends is not None:
            st.dataframe(trends.head(20), use_container_width=True)
    with tab2:
        picture("Air quality heatmap", "advanced_02_air_quality_heatmap.png")
        picture("PM2.5 scatter", "advanced_03_pm25_scatter.png")
    with tab3:
        picture("Feature importance", "advanced_04_feature_importance.png")
        importance = read_table("feature_importance_temperature.csv")
        if importance is not None:
            st.dataframe(importance, use_container_width=True)
    with tab4:
        picture("Spatial temperature", "advanced_05_spatial_temperature.png")
        picture("Continent comparison", "advanced_06_continent_comparison.png")
        st.markdown("Interactive maps")
        map_view("interactive_temperature_map.html")
        map_view("interactive_pm25_map.html")

else:  # About / mission
    st.subheader("PM Accelerator mission")
    st.success(f"**{PM_MISSION}**")
    st.write(PM_MISSION_EXTRA)
    st.markdown(f"Source: [PM Accelerator - About Us]({PM_MISSION_SOURCE})")
    st.markdown("---")
    st.subheader("About this project")
    st.write(
        "This dashboard accompanies the Weather Trend Forecasting tech assessment. "
        "It demonstrates data cleaning, EDA, forecasting with multiple models and an "
        "ensemble, plus anomaly detection, climate, environmental, feature-importance "
        "and spatial analyses. Full methodology and results are in `outputs/REPORT.md` "
        "and `README.md`."
    )
    run = read_json("run_summary.json")
    if run:
        st.caption(f"Last pipeline run: {run.get('generated_at', 'unknown')}")

st.sidebar.markdown("---")
st.sidebar.caption("Code + report: GitHub repository | Data: Kaggle Global Weather Repository")
