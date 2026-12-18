"""Load, validate, clean and preprocess the Global Weather Repository data.

The raw file is a panel: ~197 cities observed on ~25 consecutive days in
August/September 2023. Every location therefore becomes a short time series,
which is exactly what the assessment's ``lastupdated``-based analysis needs.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import country_converter as coco
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import (
    CLEAN_CSV,
    DATE_COL,
    NUMERIC_FEATURES,
    RAW_CSV,
    REDUNDANT_COLUMNS,
    TARGET,
)
from src.utils import save_csv

COLUMN_ALIASES = {
    "lastupdated": DATE_COL,
    "last_updated": DATE_COL,
}

# `country_converter` misses a couple of misspellings present in the dataset.
COUNTRY_ALIASES = {
    "Kyrghyzstan": "Kyrgyzstan",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Czechia": "Czech Republic",
    "Cote d'Ivoire": "Ivory Coast",
    "Myanmar (Burma)": "Myanmar",
}
CONTINENT_LABELS = {
    "America": "Americas",
    "Africa": "Africa",
    "Asia": "Asia",
    "Europe": "Europe",
    "Oceania": "Oceania",
}

# Columns capped (not deleted) at the 1st/99th percentile. Capping keeps the
# panel balanced while preventing a few sensor spikes from dominating models.
CAP_COLUMNS = [
    "temperature_celsius",
    "feels_like_celsius",
    "wind_kph",
    "gust_kph",
    "pressure_mb",
    "precip_mm",
    "humidity",
    "cloud",
    "visibility_km",
    "uv_index",
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
]


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the CSV and normalise the timestamp column name."""
    path = Path(path) if path is not None else RAW_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'Global Weather Repository.csv' from "
            "https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository "
            "and place it in data/ (see README)."
        )
    frame = pd.read_csv(path)
    frame = frame.rename(columns={c: COLUMN_ALIASES.get(c, c) for c in frame.columns})
    if DATE_COL not in frame.columns:
        raise ValueError(f"Expected a '{DATE_COL}'/'lastupdated' column, got {list(frame.columns)[:8]}")
    return frame


def _parse_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%d/%m/%Y %H:%M", errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_datetime(series, dayfirst=True, errors="coerce")
    return parsed


def add_geography(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach continent and latitude-band labels used by the advanced analyses."""
    frame = frame.copy()
    frame["country"] = frame["country"].replace(COUNTRY_ALIASES)
    converter = coco.CountryConverter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = frame["country"].astype(str).unique().tolist()
        continents = converter.convert(names=names, to="continent", not_found="Unknown")
    mapping = dict(zip(names, continents))
    frame["continent"] = frame["country"].map(mapping).map(CONTINENT_LABELS).fillna("Unknown")
    frame["latitude_band"] = pd.cut(
        frame["latitude"],
        bins=[-90, -23.5, 23.5, 66.5, 90],
        labels=["Southern temperate", "Tropics", "Northern temperate", "Polar"],
        include_lowest=True,
    ).astype(str)
    return frame


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Handle missing values, duplicates, redundant units and outliers.

    Returns the cleaned dataframe plus a machine-readable report that the
    report generator turns into the "Data cleaning" section.
    """
    frame = raw.copy()
    report: dict = {
        "rows_raw": int(len(frame)),
        "columns_raw": int(frame.shape[1]),
    }

    frame[DATE_COL] = _parse_dates(frame[DATE_COL])
    bad_dates = int(frame[DATE_COL].isna().sum())
    critical = [DATE_COL, "location_name", "country", TARGET]
    frame = frame.dropna(subset=critical)
    report["rows_dropped_missing_critical"] = bad_dates + int(
        raw.shape[0] - len(frame) - bad_dates
    )

    duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)
    report["duplicate_rows_removed"] = duplicates

    missing_before = frame.isna().sum()
    report["missing_values_before"] = {
        k: int(v) for k, v in missing_before.items() if v > 0
    }
    numeric_cols = frame.select_dtypes(include="number").columns.tolist()
    for column in numeric_cols:
        if frame[column].isna().any():
            frame[column] = frame[column].fillna(frame[column].median())
    for column in frame.columns:
        if column in numeric_cols or column == DATE_COL:
            continue
        if frame[column].isna().any():
            mode = frame[column].mode(dropna=True)
            if not mode.empty:
                frame[column] = frame[column].fillna(mode.iloc[0])
    report["missing_values_after"] = int(frame.isna().sum().sum())

    removed_units = [c for c in REDUNDANT_COLUMNS if c in frame.columns]
    frame = frame.drop(columns=removed_units)
    report["redundant_columns_removed"] = removed_units

    caps: dict[str, dict] = {}
    for column in CAP_COLUMNS:
        if column not in frame.columns:
            continue
        low, high = frame[column].quantile([0.01, 0.99])
        flagged = int(((frame[column] < low) | (frame[column] > high)).sum())
        frame[column] = frame[column].clip(lower=low, upper=high)
        caps[column] = {"n_capped": flagged, "p01": round(float(low), 3), "p99": round(float(high), 3)}
    report["outliers_capped_1_99_pct"] = caps
    report["total_values_capped"] = sum(item["n_capped"] for item in caps.values())

    frame[DATE_COL] = frame[DATE_COL].dt.normalize()
    frame["date"] = frame[DATE_COL]
    frame = add_geography(frame).sort_values(["date", "country", "location_name"])
    frame = frame.reset_index(drop=True)

    # Normalisation: standardized versions of every modelling feature. The
    # original units stay in the frame for human-readable reporting.
    scale_cols = [c for c in NUMERIC_FEATURES if c in frame.columns]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame[scale_cols])
    for i, column in enumerate(scale_cols):
        frame[f"{column}_scaled"] = scaled[:, i]
    report["normalized_features"] = len(scale_cols)
    report["normalization_method"] = "StandardScaler (z-score)"

    report["rows_clean"] = int(len(frame))
    report["columns_clean"] = int(frame.shape[1])
    report["date_min"] = str(frame["date"].min().date())
    report["date_max"] = str(frame["date"].max().date())
    report["locations"] = int(frame["location_name"].nunique())
    report["countries"] = int(frame["country"].nunique())
    report["continents"] = int(frame["continent"].nunique())
    return frame, report


def build_daily_series(frame: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Aggregate the panel into one daily series for time-series forecasting."""
    aggregated = frame.groupby("date").agg(
        temperature=(target, "mean"),
        temp_std=(target, "std"),
        observations=(target, "size"),
        precipitation=("precip_mm", "mean"),
        humidity=("humidity", "mean"),
        pm25=("air_quality_PM2.5", "mean"),
    )
    full_index = pd.date_range(aggregated.index.min(), aggregated.index.max(), freq="D")
    aggregated = aggregated.reindex(full_index)
    for column in aggregated.columns:
        aggregated[column] = aggregated[column].interpolate(limit_direction="both")
    aggregated.index.name = "date"
    return aggregated


def persist_clean_data(frame: pd.DataFrame, report: dict) -> None:
    """Write the analysis-ready dataset and the cleaning report."""
    out = frame.copy()
    out[DATE_COL] = out[DATE_COL].dt.strftime("%Y-%m-%d %H:%M")
    save_csv(out, CLEAN_CSV.name, root=True)
    from src.utils import save_json

    save_json(report, "cleaning_report.json")
