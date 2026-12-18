"""Basic exploratory data analysis (assessment part 1).

Produces the trends, correlations and temperature/precipitation visualisations
required by the brief, plus machine-readable tables for the report.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import SECONDARY_TARGET, TARGET
from src.utils import correlation_table, save_csv, save_fig, set_style

KEY_NUMERIC = [
    TARGET, "feels_like_celsius", "humidity", "precip_mm", "wind_kph",
    "gust_kph", "pressure_mb", "cloud", "visibility_km", "uv_index",
    "air_quality_PM2.5", "air_quality_PM10", "latitude",
]


def run_eda(frame: pd.DataFrame, daily: pd.DataFrame, cleaning_report: dict) -> dict:
    """Create all basic EDA figures and tables; return a summary dictionary."""
    set_style()
    artifacts: dict[str, str] = {}

    # 1. Data-quality overview -------------------------------------------------
    missing = cleaning_report.get("missing_values_before", {})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    if missing:
        pd.Series(missing).sort_values(ascending=False).head(10).plot.barh(ax=axes[0], color="#4c72b0")
        axes[0].invert_yaxis()
    else:
        axes[0].text(0.5, 0.5, "No missing values in raw dataset", ha="center", va="center")
        axes[0].axis("off")
    axes[0].set_title("Missing values before cleaning")
    axes[0].set_xlabel("count")

    capped = {k: v["n_capped"] for k, v in cleaning_report.get("outliers_capped_1_99_pct", {}).items()}
    pd.Series(capped).sort_values(ascending=False).head(10).plot.barh(ax=axes[1], color="#c44e52")
    axes[1].invert_yaxis()
    axes[1].set_title("Values capped at 1st/99th percentile")
    axes[1].set_xlabel("count")
    save_fig(fig, "eda_01_data_quality.png")
    artifacts["data_quality"] = "figures/eda_01_data_quality.png"

    # 2. Temperature and precipitation distributions --------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    sns.histplot(frame[TARGET], bins=40, kde=True, ax=axes[0, 0], color="#4c72b0")
    axes[0, 0].set_title(f"Distribution of temperature ({TARGET})")
    sns.histplot(frame[SECONDARY_TARGET], bins=40, kde=True, ax=axes[0, 1], color="#55a868")
    axes[0, 1].set_title("Distribution of precipitation (mm)")
    sns.boxplot(data=frame, x="continent", y=TARGET, ax=axes[1, 0])
    axes[1, 0].tick_params(axis="x", rotation=30)
    axes[1, 0].set_title("Temperature by continent")
    sns.boxplot(data=frame, x="continent", y=SECONDARY_TARGET, ax=axes[1, 1])
    axes[1, 1].tick_params(axis="x", rotation=30)
    axes[1, 1].set_title("Precipitation by continent")
    save_fig(fig, "eda_02_distributions.png")
    artifacts["distributions"] = "figures/eda_02_distributions.png"

    # 3. Daily trends (the required temperature & precipitation visualisation)-
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(daily.index, daily["temperature"], color="#4c72b0", lw=2, label="Mean temperature (°C)")
    ax.fill_between(
        daily.index,
        daily["temperature"] - daily["temp_std"].fillna(0),
        daily["temperature"] + daily["temp_std"].fillna(0),
        color="#4c72b0", alpha=0.15, label="±1 SD across cities",
    )
    ax.set_ylabel("Temperature (°C)")
    ax.set_xlabel("Date")
    ax.set_title("Global daily mean temperature and precipitation")
    ax2 = ax.twinx()
    ax2.bar(daily.index, daily["precipitation"], width=0.6, color="#55a868", alpha=0.45, label="Mean precipitation (mm)")
    ax2.set_ylabel("Precipitation (mm)")
    lines, labels = ax.get_legend_handles_labels()
    bars, bar_labels = ax2.get_legend_handles_labels()
    ax.legend(lines + bars, labels + bar_labels, loc="upper left", fontsize=9)
    save_fig(fig, "eda_03_daily_temperature_precipitation.png")
    artifacts["daily_temperature_precipitation"] = "figures/eda_03_daily_temperature_precipitation.png"

    # 4. Correlation heatmap --------------------------------------------------
    corr = correlation_table(frame, KEY_NUMERIC)
    save_csv(corr.reset_index().rename(columns={"index": "feature"}), "correlation_matrix.csv")
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
    plt.title("Pearson correlation of key weather variables")
    save_fig(plt.gcf(), "eda_04_correlation_heatmap.png")
    artifacts["correlation"] = "figures/eda_04_correlation_heatmap.png"

    # 5. Weather conditions and weekly cycle ----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    frame["condition_text"].value_counts().head(10).plot.barh(ax=axes[0], color="#8172b3")
    axes[0].invert_yaxis()
    axes[0].set_title("Most common weather conditions")
    weekday = frame.groupby(frame["date"].dt.day_name())[TARGET].mean()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday.reindex(order).plot.bar(ax=axes[1], color="#ccb974")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].set_title("Mean temperature by day of week")
    axes[1].set_ylabel("°C")
    save_fig(fig, "eda_05_conditions_weekday.png")
    artifacts["conditions_weekday"] = "figures/eda_05_conditions_weekday.png"

    # 6. Spatial signal: latitude vs temperature ------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        frame["latitude"], frame[TARGET], c=frame["humidity"],
        cmap="viridis", s=22, alpha=0.8,
    )
    fig.colorbar(scatter, ax=ax, label="Humidity (%)")
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Temperature vs latitude (colour = humidity)")
    save_fig(fig, "eda_06_latitude_temperature.png")
    artifacts["latitude_temperature"] = "figures/eda_06_latitude_temperature.png"

    # 7. Tables used by the report -------------------------------------------
    save_csv(daily.reset_index(), "daily_aggregates.csv")
    continent_summary = frame.groupby("continent").agg(
        locations=("location_name", "nunique"),
        mean_temperature=(TARGET, "mean"),
        mean_precipitation=(SECONDARY_TARGET, "mean"),
        mean_humidity=("humidity", "mean"),
        mean_pm25=("air_quality_PM2.5", "mean"),
    ).round(2).sort_values("mean_temperature", ascending=False).reset_index()
    save_csv(continent_summary, "continent_summary.csv")

    summary = {
        "rows": int(len(frame)),
        "locations": int(frame["location_name"].nunique()),
        "countries": int(frame["country"].nunique()),
        "days": int(daily.shape[0]),
        "date_min": str(frame["date"].min().date()),
        "date_max": str(frame["date"].max().date()),
        "mean_temperature": round(float(frame[TARGET].mean()), 2),
        "mean_precipitation": round(float(frame[SECONDARY_TARGET].mean()), 2),
        "temp_humidity_corr": round(float(corr.loc[TARGET, "humidity"]), 3),
        "temp_latitude_corr": round(float(corr.loc[TARGET, "latitude"]), 3),
        "artifacts": artifacts,
    }
    return summary
