"""Advanced track: climate, environment, feature importance and spatial EDA."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import folium
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from config import AIR_QUALITY_COLS, MAPS_DIR, OUTPUT_DIR, RANDOM_STATE, SECONDARY_TARGET, TARGET
from src.utils import correlation_table, save_csv, save_fig, save_json, set_style


def _trend_by_location(frame: pd.DataFrame) -> pd.DataFrame:
    """Ordinary least-squares temperature slope (°C/day) for each city."""
    rows = []
    keys = ["location_name", "country", "continent", "latitude"]
    for (location, country, continent, latitude), group in frame.groupby(keys):
        x = (group["date"] - group["date"].min()).dt.days.to_numpy(dtype=float)
        y = group[TARGET].to_numpy(dtype=float)
        if len(x) < 3 or np.ptp(x) == 0:
            continue
        slope = float(np.polyfit(x, y, 1)[0])
        rows.append({
            "location_name": location,
            "country": country,
            "continent": continent,
            "latitude": float(latitude),
            "slope_c_per_day": round(slope, 4),
            "change_over_window_c": round(slope * (x.max() - x.min()), 3),
            "mean_temperature": round(float(y.mean()), 2),
        })
    return pd.DataFrame(rows).sort_values("slope_c_per_day", ascending=False)


def _climate_analysis(frame: pd.DataFrame) -> dict:
    set_style()
    trends = _trend_by_location(frame)
    save_csv(trends, "climate_city_trends.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    regional = frame.groupby(["date", "continent"])[TARGET].mean().unstack()
    for continent in regional.columns:
        axes[0].plot(regional.index, regional[continent], lw=1.8, label=continent, alpha=0.9)
    axes[0].set_title("Daily mean temperature by continent")
    axes[0].set_ylabel("°C")
    axes[0].legend(fontsize=8, ncol=2)

    band = frame.groupby("latitude_band")[TARGET].agg(["mean", "median", "count"])
    band = band.reindex(["Tropics", "Northern temperate", "Southern temperate", "Polar"]).dropna(how="all")
    band["mean"].plot.bar(ax=axes[1], color="#4c72b0")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("Mean temperature by latitude band")
    axes[1].set_ylabel("°C")
    save_fig(fig, "advanced_01_climate_trends.png")

    country_means = frame.groupby("country")[TARGET].mean().sort_values(ascending=False).round(2)
    save_csv(country_means.rename("mean_temperature").reset_index(), "climate_country_temperatures.csv")

    top = trends.head(8)[["location_name", "country", "slope_c_per_day"]]
    bottom = trends.tail(8)[["location_name", "country", "slope_c_per_day"]]
    return {
        "n_cities_trended": int(len(trends)),
        "median_slope": round(float(trends["slope_c_per_day"].median()), 4),
        "warming_cities": int((trends["slope_c_per_day"] > 0).sum()),
        "cooling_cities": int((trends["slope_c_per_day"] < 0).sum()),
        "warmest_country": f"{country_means.index[0]} ({country_means.iloc[0]} °C)",
        "coolest_country": f"{country_means.index[-1]} ({country_means.iloc[-1]} °C)",
        "fastest_warming": f"{top.iloc[0]['location_name']} ({top.iloc[0]['slope_c_per_day']:+.3f} °C/day)",
        "strongest_cooling": f"{bottom.iloc[-1]['location_name']} ({bottom.iloc[-1]['slope_c_per_day']:+.3f} °C/day)",
    }


def _environmental_analysis(frame: pd.DataFrame) -> dict:
    set_style()
    weather = [TARGET, "humidity", "wind_kph", "precip_mm", "pressure_mb", "cloud", "visibility_km"]
    corr = correlation_table(frame, weather + AIR_QUALITY_COLS)
    aq_corr = corr.loc[AIR_QUALITY_COLS, weather]
    save_csv(aq_corr.reset_index().rename(columns={"index": "air_quality_metric"}), "environment_aq_weather_correlation.csv")

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(aq_corr, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0, ax=ax,
                cbar_kws={"shrink": 0.85}, annot_kws={"size": 8})
    ax.set_title("Air quality vs weather parameters (Pearson r)")
    save_fig(fig, "advanced_02_air_quality_heatmap.png")

    # Which weather variables best explain PM2.5? ---------------------------
    features = [
        "temperature_celsius", "humidity", "wind_kph", "precip_mm",
        "pressure_mb", "cloud", "visibility_km", "latitude", "longitude",
    ]
    dummy = pd.get_dummies(frame["continent"], prefix="continent", dtype=float)
    X = pd.concat([frame[features].astype(float), dummy], axis=1)
    y = frame["air_quality_PM2.5"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    model = RandomForestRegressor(
        n_estimators=250, max_depth=8, min_samples_leaf=3,
        random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(X_train, y_train)
    prediction = model.predict(X_test)
    aq_model = {
        "r2": round(float(r2_score(y_test, prediction)), 3),
        "mae": round(float(mean_absolute_error(y_test, prediction)), 3),
    }
    importance = pd.DataFrame({
        "feature": X.columns,
        "random_forest_importance": np.round(model.feature_importances_, 5),
    }).sort_values("random_forest_importance", ascending=False)
    save_csv(importance, "environment_pm25_importance.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(frame["wind_kph"], frame["air_quality_PM2.5"], s=10, alpha=0.35, color="#4c72b0")
    axes[0].set_xlabel("Wind speed (kph)")
    axes[0].set_ylabel("PM2.5")
    axes[0].set_title("PM2.5 vs wind speed")
    axes[1].scatter(frame["humidity"], frame["air_quality_PM2.5"], s=10, alpha=0.35, color="#55a868")
    axes[1].set_xlabel("Humidity (%)")
    axes[1].set_ylabel("PM2.5")
    axes[1].set_title("PM2.5 vs humidity")
    save_fig(fig, "advanced_03_pm25_scatter.png")

    # Strongest absolute correlation (excluding self-correlations) ----------
    flat = aq_corr.stack()
    strongest = flat.abs().idxmax()
    return {
        "strongest_pair": f"{strongest[0]} ~ {strongest[1]}",
        "strongest_r": round(float(flat.loc[strongest]), 3),
        "pm25_model_r2": aq_model["r2"],
        "pm25_model_mae": aq_model["mae"],
        "top_pm25_driver": importance.iloc[0]["feature"],
    }


def _feature_importance(frame: pd.DataFrame) -> dict:
    """Rank temperature drivers with two independent techniques."""
    set_style()
    features = [
        "latitude", "longitude", "humidity", "wind_kph", "pressure_mb",
        "precip_mm", "cloud", "visibility_km", "uv_index", "gust_kph",
        "air_quality_PM2.5", "air_quality_PM10", "air_quality_Carbon_Monoxide",
        "air_quality_Ozone", "air_quality_Nitrogen_dioxide",
        "air_quality_Sulphur_dioxide", "moon_illumination",
    ]
    frame = frame.copy()
    frame["day_of_year"] = frame["date"].dt.dayofyear.astype(float)
    features.append("day_of_year")
    dummies = pd.get_dummies(frame["continent"], prefix="continent", dtype=float)
    X = pd.concat([frame[features].astype(float), dummies], axis=1)
    y = frame[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    model = RandomForestRegressor(
        n_estimators=300, max_depth=10, min_samples_leaf=3,
        random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(X_train, y_train)

    perm = permutation_importance(
        model, X_test, y_test, n_repeats=5,
        scoring="neg_mean_absolute_error", random_state=RANDOM_STATE, n_jobs=-1,
    )
    table = pd.DataFrame({
        "feature": X.columns,
        "rf_importance": np.round(model.feature_importances_, 5),
        "permutation_importance_mae": np.round(-perm.importances_mean, 5),
    }).sort_values("rf_importance", ascending=False)
    save_csv(table, "feature_importance_temperature.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    table.head(15).sort_values("rf_importance").plot.barh(
        x="feature", y="rf_importance", ax=axes[0], color="#4c72b0", legend=False
    )
    axes[0].set_title("Random Forest impurity importance")
    table.nlargest(15, "permutation_importance_mae").sort_values("permutation_importance_mae").plot.barh(
        x="feature", y="permutation_importance_mae", ax=axes[1], color="#c44e52", legend=False
    )
    axes[1].set_title("Permutation importance (Δ MAE)")
    save_fig(fig, "advanced_04_feature_importance.png")

    return {
        "top_rf": table.iloc[0]["feature"],
        "top_permutation": table.nlargest(1, "permutation_importance_mae").iloc[0]["feature"],
        "model_r2": round(float(r2_score(y_test, model.predict(X_test))), 3),
    }


def _color_for(value: float, low: float, high: float, palette: str = "coolwarm") -> str:
    norm = mpl.colors.Normalize(vmin=low, vmax=high)
    return mpl.colors.to_hex(plt.get_cmap(palette)(norm(value))[:3])


def _spatial_analysis(frame: pd.DataFrame) -> dict:
    set_style()
    locations = frame.groupby(
        ["location_name", "country", "continent", "latitude", "longitude"], as_index=False
    ).agg(
        temperature=(TARGET, "mean"),
        precipitation=(SECONDARY_TARGET, "mean"),
        pm25=("air_quality_PM2.5", "mean"),
        humidity=("humidity", "mean"),
    )
    save_csv(locations.round(2), "spatial_location_summary.csv")

    fig, ax = plt.subplots(figsize=(11, 5))
    scatter = ax.scatter(
        locations["longitude"], locations["latitude"],
        c=locations["temperature"], cmap="coolwarm", s=35, alpha=0.9,
        edgecolor="black", linewidth=0.3,
    )
    fig.colorbar(scatter, ax=ax, label="Mean temperature (°C)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Geographic distribution of mean temperature")
    save_fig(fig, "advanced_05_spatial_temperature.png")

    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    center = [locations["latitude"].mean(), locations["longitude"].mean()]
    map_paths = {}
    for column, caption, palette in [
        ("temperature", "Mean temperature (°C)", "coolwarm"),
        ("pm25", "Mean PM2.5", "YlOrRd"),
    ]:
        low, high = locations[column].quantile([0.02, 0.98])
        weather_map = folium.Map(location=center, zoom_start=2, tiles="OpenStreetMap")
        for _, row in locations.iterrows():
            value = float(row[column])
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=5,
                popup=folium.Popup(
                    f"<b>{row['location_name']}, {row['country']}</b><br>"
                    f"{caption}: {value:.2f}<br>"
                    f"Humidity: {row['humidity']:.1f}%",
                    max_width=260,
                ),
                tooltip=f"{row['location_name']}: {value:.1f}",
                color="black", weight=0.5,
                fill=True, fill_color=_color_for(value, low, high, palette),
                fill_opacity=0.85,
            ).add_to(weather_map)
        path = MAPS_DIR / f"interactive_{column}_map.html"
        weather_map.save(str(path))
        map_paths[column] = path.relative_to(OUTPUT_DIR).as_posix()
    return {"n_locations_mapped": int(len(locations)), "maps": map_paths}


def _geographical_patterns(frame: pd.DataFrame) -> dict:
    set_style()
    metrics = ["temperature_celsius", SECONDARY_TARGET, "humidity", "air_quality_PM2.5"]
    titles = ["Mean temperature (°C)", "Mean precipitation (mm)", "Mean humidity (%)", "Mean PM2.5"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    summary = frame.groupby("continent")[metrics].mean().sort_values("temperature_celsius", ascending=False)
    for ax, column, title in zip(axes.flat, metrics, titles):
        summary[column].sort_values(ascending=False).plot.bar(ax=ax, color="#4c72b0", alpha=0.9)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    save_fig(fig, "advanced_06_continent_comparison.png")

    warm_cold = frame.groupby("country")[[TARGET, SECONDARY_TARGET, "air_quality_PM2.5"]].mean().round(2)
    save_csv(warm_cold.sort_values(TARGET, ascending=False).reset_index(), "geography_country_summary.csv")
    return {
        "warmest_continent": summary.index[0],
        "coolest_continent": summary.index[-1],
        "highest_pm25_continent": summary["air_quality_PM2.5"].idxmax(),
    }


def run_advanced_analysis(frame: pd.DataFrame) -> dict:
    """Execute every advanced analysis and combine the numeric findings."""
    result = {
        "climate": _climate_analysis(frame),
        "environment": _environmental_analysis(frame),
        "importance": _feature_importance(frame),
        "spatial": _spatial_analysis(frame),
        "geography": _geographical_patterns(frame),
    }
    save_json(result, "advanced_findings.json")
    return result
