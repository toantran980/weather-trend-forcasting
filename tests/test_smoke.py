"""Fast smoke tests for the core pipeline contracts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import RAW_CSV, TARGET  # noqa: E402
from src.data_loader import build_daily_series, clean_data, load_raw  # noqa: E402
from src.utils import regression_metrics  # noqa: E402


def test_raw_dataset_loads_with_expected_schema() -> None:
    raw = load_raw()
    assert RAW_CSV.exists()
    assert len(raw) > 4000
    assert TARGET in raw.columns
    assert "last_updated" in raw.columns


def test_cleaning_and_daily_aggregation() -> None:
    raw = load_raw()
    clean, report = clean_data(raw)
    assert report["rows_clean"] > 0
    assert "continent" in clean.columns
    assert (clean[[c for c in clean.columns if c.endswith("_scaled")]].shape[1] > 0)
    daily = build_daily_series(clean)
    assert daily.shape[0] >= 20
    assert not daily["temperature"].isna().any()


def test_regression_metrics_basic() -> None:
    actual = np.array([20.0, 21.0, 22.0])
    predicted = np.array([20.0, 21.0, 22.0])
    metrics = regression_metrics(actual, predicted)
    assert metrics["MAE"] == 0
    assert metrics["RMSE"] == 0
    assert np.isclose(metrics["R2"], 1.0)


def test_dashboard_and_pipeline_entrypoints_exist() -> None:
    assert (ROOT / "run_all.py").exists()
    assert (ROOT / "dashboard" / "app.py").exists()
    assert (ROOT / "requirements.txt").exists()
