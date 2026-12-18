"""Shared plotting and evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; required for CI / scheduled runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, OUTPUT_DIR, TABLES_DIR


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline."""
    for directory in (OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, OUTPUT_DIR / "maps"):
        directory.mkdir(parents=True, exist_ok=True)


def set_style() -> None:
    """Apply a consistent, presentation-ready matplotlib/seaborn style."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 110,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "figure.autolayout": True,
    })


def save_fig(fig: plt.Figure, filename: str) -> Path:
    """Save a figure into outputs/figures and close it to free memory."""
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_csv(frame: pd.DataFrame, filename: str, *, root: bool = False) -> Path:
    """Save a dataframe into outputs/tables, or outputs/ when ``root=True``."""
    path = OUTPUT_DIR / filename if root else TABLES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def save_json(payload: dict, filename: str) -> Path:
    path = OUTPUT_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def regression_metrics(y_true, y_pred, scale: float | None = None) -> dict[str, float]:
    """MAE, RMSE, MAPE, R2 and MASE for a forecast backtest.

    MAPE is computed on a guarded denominator so zero/near-zero targets do not
    produce infinities. MASE uses the mean in-sample absolute step change as
    its scale (passed by the forecasting module, else estimated from truth).
    """
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]
    if actual.size == 0:
        return {key: float("nan") for key in ("MAE", "RMSE", "MAPE", "R2", "MASE")}

    error = predicted - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mape = float(np.mean(np.abs(error) / np.maximum(np.abs(actual), 1e-8)) * 100)

    if actual.size > 1 and np.var(actual) > 0:
        ss_res = float(np.sum(error ** 2))
        ss_tot = float(np.sum((actual - actual.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = float("nan")

    if scale is None:
        scale = np.mean(np.abs(np.diff(actual))) if actual.size > 1 else 1.0
    mase = mae / scale if scale and scale > 0 else float("nan")

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 4),
        "R2": round(r2, 4) if np.isfinite(r2) else float("nan"),
        "MASE": round(mase, 4),
    }


def correlation_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pairwise Pearson correlations, rounded for reporting."""
    available = [c for c in columns if c in df.columns]
    return df[available].corr(numeric_only=True).round(3)
