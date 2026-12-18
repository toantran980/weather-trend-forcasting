"""Advanced EDA: anomaly / outlier detection and characterisation.

Three complementary techniques are combined: robust IQR fences, z-scores and
Isolation Forest. Rows flagged by Isolation Forest *and* by either statistical
rule are treated as high-confidence anomalies for the deeper analysis.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE
from src.utils import save_csv, save_fig, set_style

ANOMALY_FEATURES = [
    "temperature_celsius", "feels_like_celsius", "wind_kph", "pressure_mb",
    "precip_mm", "humidity", "cloud", "visibility_km", "gust_kph",
    "air_quality_Carbon_Monoxide", "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5", "air_quality_PM10",
]


def run_anomaly_detection(frame: pd.DataFrame) -> dict:
    """Flag, quantify and visualise anomalous weather observations."""
    set_style()
    columns = [c for c in ANOMALY_FEATURES if c in frame.columns]
    data = frame[columns].astype(float)

    # 1. Z-score -------------------------------------------------------------
    z_scores = (data - data.mean()) / data.std(ddof=0).replace(0, np.nan)
    frame["max_abs_zscore"] = z_scores.abs().max(axis=1).fillna(0)
    frame["is_zscore_anomaly"] = frame["max_abs_zscore"] > 3

    # 2. IQR fences ----------------------------------------------------------
    iqr_flag = pd.Series(False, index=frame.index)
    for column in columns:
        q1, q3 = data[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_flag |= (data[column] < q1 - 1.5 * iqr) | (data[column] > q3 + 1.5 * iqr)
    frame["is_iqr_anomaly"] = iqr_flag

    # 3. Isolation Forest ----------------------------------------------------
    scaled = StandardScaler().fit_transform(data)
    iso = IsolationForest(
        n_estimators=200, contamination=0.02, random_state=RANDOM_STATE, n_jobs=-1
    )
    frame["is_iforest_anomaly"] = iso.fit_predict(scaled) == -1
    frame["anomaly_consensus"] = frame["is_iforest_anomaly"] & (
        frame["is_zscore_anomaly"] | frame["is_iqr_anomaly"]
    )

    counts = {
        "Z-score (|z| > 3)": int(frame["is_zscore_anomaly"].sum()),
        "IQR (1.5 x IQR)": int(frame["is_iqr_anomaly"].sum()),
        "Isolation Forest (2%)": int(frame["is_iforest_anomaly"].sum()),
        "Consensus (high confidence)": int(frame["anomaly_consensus"].sum()),
    }
    summary = pd.DataFrame(
        [{"method": k, "n_flagged": v, "pct_of_rows": round(100 * v / len(frame), 2)}
         for k, v in counts.items()]
    )
    save_csv(summary, "anomaly_summary.csv")

    flagged = frame.loc[
        frame["anomaly_consensus"],
        ["date", "country", "location_name", "continent", "condition_text",
         "temperature_celsius", "humidity", "precip_mm", "wind_kph",
         "air_quality_PM2.5", "max_abs_zscore"],
    ].sort_values("max_abs_zscore", ascending=False)
    save_csv(flagged.assign(date=flagged["date"].dt.strftime("%Y-%m-%d")), "anomaly_examples.csv")

    # Figure: the flagged points in weather space ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for label, colour in [(False, "#4c72b0"), (True, "#c44e52")]:
        subset = frame[frame["anomaly_consensus"] == label]
        axes[0].scatter(subset["temperature_celsius"], subset["humidity"],
                        s=14, alpha=0.6, c=colour,
                        label="Consensus anomaly" if label else "Normal")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Humidity (%)")
    axes[0].set_title("Temperature vs humidity: flagged anomalies")
    axes[0].legend(fontsize=9)

    by_continent = frame.groupby("continent")["anomaly_consensus"].mean().mul(100).sort_values()
    by_continent.plot.barh(ax=axes[1], color="#8172b3")
    axes[1].set_xlabel("Anomaly rate (%)")
    axes[1].set_title("Consensus anomaly rate by continent")
    save_fig(fig, "anomaly_01_detection.png")

    # Figure: PM2.5 distribution and outliers --------------------------------
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=frame, x="continent", y="air_quality_PM2.5", ax=ax, showfliers=True)
    ax.tick_params(axis="x", rotation=30)
    ax.set_title("PM2.5 distribution by continent (points beyond whiskers = outliers)")
    save_fig(fig, "anomaly_02_pm25_outliers.png")

    return {
        "counts": counts,
        "consensus_n": counts["Consensus (high confidence)"],
        "consensus_pct": round(100 * counts["Consensus (high confidence)"] / len(frame), 2),
        "top_anomaly": (
            f"{flagged.iloc[0]['location_name']}, {flagged.iloc[0]['country']} "
            f"on {flagged.iloc[0]['date'].date()}" if not flagged.empty else "none"
        ),
    }
