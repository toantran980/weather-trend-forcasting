"""Time-series forecasting with a backtest, multiple models and an ensemble.

The assessment asks for a basic forecasting model using ``lastupdated`` and,
for the advanced track, several models plus an ensemble. All models are
backtested on the same held-out 5-day window so the comparison is fair.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from config import HORIZON, RANDOM_STATE, SEASONAL_PERIOD, TEST_SIZE
from src.utils import regression_metrics, save_csv, save_fig, set_style

LAGS = (1, 2, 3, SEASONAL_PERIOD)
WINDOWS = (3, 7)
FEATURE_ORDER = (
    [f"lag_{lag}" for lag in LAGS]
    + [f"roll_mean_{window}" for window in WINDOWS]
    + ["trend", "day_of_week", "day_of_year"]
)


def _supervised(series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Turn a series into lag/rolling/calendar features for ML regressors."""
    features = pd.DataFrame(index=series.index)
    values = series.astype(float)
    for lag in LAGS:
        features[f"lag_{lag}"] = values.shift(lag)
    for window in WINDOWS:
        features[f"roll_mean_{window}"] = values.shift(1).rolling(window).mean()
    features["trend"] = np.arange(len(series), dtype=float)
    features["day_of_week"] = series.index.dayofweek.astype(float)
    features["day_of_year"] = series.index.dayofyear.astype(float)
    valid = features.dropna()
    return valid[list(FEATURE_ORDER)], values.loc[valid.index]


def _feature_row(history: pd.Series, next_date: pd.Timestamp) -> pd.DataFrame:
    """Build the same feature vector for a recursive one-step-ahead forecast."""
    values = history.astype(float).values
    row: dict[str, float] = {}
    for lag in LAGS:
        row[f"lag_{lag}"] = values[-lag] if len(values) >= lag else values[-1]
    for window in WINDOWS:
        row[f"roll_mean_{window}"] = float(np.mean(values[-window:]))
    row["trend"] = float(len(values))
    row["day_of_week"] = float(next_date.dayofweek)
    row["day_of_year"] = float(next_date.dayofyear)
    return pd.DataFrame([row], columns=FEATURE_ORDER)


def _ml_forecast(model, history: pd.Series, steps: int) -> np.ndarray:
    """Recursive multi-step forecast for a fitted sklearn-style model."""
    running = history.copy()
    predictions: list[float] = []
    for step in range(steps):
        next_date = running.index[-1] + pd.Timedelta(days=1)
        prediction = float(np.asarray(model.predict(_feature_row(running, next_date))).ravel()[0])
        predictions.append(prediction)
        running = pd.concat([
            running,
            pd.Series([prediction], index=pd.DatetimeIndex([next_date]), name=running.name),
        ])
    return np.asarray(predictions)


def _fit_ml_models(train: pd.Series) -> dict[str, object]:
    X, y = _supervised(train)
    if X.empty:
        return {}
    return {
        "Linear Regression": LinearRegression().fit(X, y),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=4, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ).fit(X, y),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.1,
            random_state=RANDOM_STATE,
        ).fit(X, y),
    }


def _fit_stats_models(train: pd.Series) -> dict[str, object]:
    """Fit Holt exponential smoothing and an AIC-selected ARIMA (best effort)."""
    fitted: dict[str, object] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            fitted["Holt Exponential Smoothing"] = ExponentialSmoothing(
                train, trend="add", damped_trend=True, initialization_method="estimated"
            ).fit(optimized=True)
        except Exception as exc:  # pragma: no cover - depends on statsmodels build
            print(f"  ! Holt smoothing skipped: {exc}")
        try:
            from statsmodels.tsa.arima.model import ARIMA

            best = None
            for p in (0, 1, 2):
                for d in (0, 1):
                    for q in (0, 1, 2):
                        try:
                            candidate = ARIMA(
                                train, order=(p, d, q), trend="n" if d else "c"
                            ).fit()
                            if np.isfinite(candidate.aic) and (best is None or candidate.aic < best[0]):
                                best = (candidate.aic, candidate, (p, d, q))
                        except Exception:
                            continue
            if best is not None:
                fitted[f"ARIMA{best[2]}"] = best[1]
        except Exception as exc:  # pragma: no cover
            print(f"  ! ARIMA skipped: {exc}")
    return fitted


def _predict_named(name: str, model, train: pd.Series, steps: int) -> np.ndarray:
    """Produce a horizon-length forecast for one fitted model."""
    if name == "Naive (last value)":
        return np.repeat(float(train.iloc[-1]), steps)
    if name == f"Seasonal Naive (lag {SEASONAL_PERIOD})":
        predictions = []
        for date in pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=steps, freq="D"):
            prior = date - pd.Timedelta(days=SEASONAL_PERIOD)
            predictions.append(float(train.loc[prior]) if prior in train.index else float(train.iloc[-1]))
        return np.asarray(predictions)
    if name.startswith("Moving Average"):
        return _ml_forecast(_ConstantAverage(list(train.values[-3:])), train, steps)
    if hasattr(model, "forecast"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(model.forecast(steps), dtype=float)
    return _ml_forecast(model, train, steps)


class _ConstantAverage:
    """Tiny adapter so a moving average can use the recursive forecast loop."""

    def __init__(self, values: list[float]):
        self.values = np.asarray(values, dtype=float)

    def predict(self, _features: pd.DataFrame) -> np.ndarray:
        return np.array([self.values.mean()])


def _baselines(train: pd.Series) -> dict[str, object]:
    return {
        "Naive (last value)": None,
        f"Seasonal Naive (lag {SEASONAL_PERIOD})": None,
        "Moving Average (3d)": None,
    }


def _fit_all(series: pd.Series) -> dict[str, object]:
    """Fit every model family on a given series."""
    models = _baselines(series)
    models.update(_fit_ml_models(series))
    models.update(_fit_stats_models(series))
    return models


def _predict_all(models: dict[str, object], train: pd.Series, steps: int) -> dict[str, np.ndarray]:
    """Backtest/forecast every fitted model over ``steps`` days."""
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        try:
            predictions[name] = _predict_named(name, model, train, steps)
        except Exception as exc:  # keep the comparison running if one model fails
            print(f"  ! {name} failed: {exc}")
    return predictions


def _validation_weights(series: pd.Series, validation_size: int) -> dict[str, float]:
    """Inverse-RMSE weights learned on a rolling validation window.

    The weights use only data before the final holdout, so they never leak
    information from the test set into the ensemble.
    """
    if len(series) <= validation_size + 8:
        return {}
    inner_train, validation = series.iloc[:-validation_size], series.iloc[-validation_size:]
    inner_models = _fit_all(inner_train)
    inner_predictions = _predict_all(inner_models, inner_train, validation_size)
    errors = {}
    for name, prediction in inner_predictions.items():
        rmse = regression_metrics(validation.values, prediction)["RMSE"]
        if np.isfinite(rmse) and rmse > 0:
            errors[name] = rmse
    if not errors:
        return {}
    inverse = {name: 1.0 / rmse for name, rmse in errors.items()}
    total = sum(inverse.values())
    return {name: value / total for name, value in inverse.items()}


def run_forecasting(daily: pd.DataFrame, test_size: int = TEST_SIZE, horizon: int = HORIZON) -> dict:
    """Backtest all models, rank them, and produce a 7-day ensemble forecast."""
    set_style()
    series = daily["temperature"].astype(float)
    train, test = series.iloc[:-test_size], series.iloc[-test_size:]
    scale = float(np.mean(np.abs(np.diff(train.values)))) or 1.0

    models = _fit_all(train)
    predictions = _predict_all(models, train, len(test))

    # Ensemble A: unweighted mean of the statistical + ML forecasts (baselines
    # excluded so the benchmark is not a naive carry-forward).
    mean_members = [
        name for name in predictions
        if not name.startswith(("Naive", "Seasonal Naive", "Moving Average"))
    ]
    if mean_members:
        predictions["Ensemble (mean of models)"] = np.mean(
            np.vstack([predictions[name] for name in mean_members]), axis=0
        )

    # Ensemble B: inverse-RMSE weights learned on a separate validation window.
    validation_size = min(5, max(2, len(train) // 4))
    weights = _validation_weights(train, validation_size)
    ensemble_members = [name for name in predictions if name in weights]
    if ensemble_members:
        matrix = np.vstack([predictions[name] for name in ensemble_members])
        weight_vector = np.array([weights[name] for name in ensemble_members])
        predictions["Ensemble (validation-weighted)"] = np.average(matrix, axis=0, weights=weight_vector)
        save_csv(
            pd.DataFrame({
                "model": ensemble_members,
                "weight": [round(weights[name], 5) for name in ensemble_members],
            }).sort_values("weight", ascending=False),
            "ensemble_weights.csv",
        )

    rows = []
    for name, pred in predictions.items():
        rows.append({
            "model": name,
            **regression_metrics(test.values, pred, scale=scale),
        })
    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    save_csv(metrics, "forecast_metrics.csv")

    comparison = pd.DataFrame({"date": test.index, "actual": test.values})
    for name, pred in predictions.items():
        comparison[name] = pred
    save_csv(comparison, "forecast_backtest_predictions.csv")

    # Figure: actual vs predicted -------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(train.index, train.values, color="black", lw=1.8, label="Train (observed)")
    ax.plot(test.index, test.values, color="black", lw=2.6, marker="o", label="Test (observed)")
    styles = ["--", ":", "-.", "--"]
    for i, (name, pred) in enumerate(predictions.items()):
        ax.plot(test.index, pred, styles[i % len(styles)], lw=1.5, alpha=0.85, label=name)
    ax.axvline(test.index[0], color="grey", lw=1, alpha=0.6)
    ax.set_title(f"Backtest: {len(test)}-day holdout of daily mean temperature")
    ax.set_ylabel("°C")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    save_fig(fig, "forecast_01_model_comparison.png")

    # Figure: RMSE ranking ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    ranked = metrics.sort_values("RMSE", ascending=True)
    ax.barh(ranked["model"], ranked["RMSE"],
            color=["#55a868" if m.startswith("Ensemble") else "#4c72b0" for m in ranked["model"]])
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (°C, lower is better)")
    ax.set_title("Forecast model comparison on the held-out days")
    save_fig(fig, "forecast_02_rmse_ranking.png")

    # Figure: residuals of the winning model --------------------------------
    best_model = metrics.iloc[0]["model"]
    residuals = comparison["actual"].values - comparison[best_model].values
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(comparison["date"], residuals, color="#c44e52", alpha=0.8)
    ax.axhline(0, color="black", lw=1)
    ax.set_title(f"Residuals - {best_model} (actual - predicted)")
    ax.set_ylabel("°C")
    save_fig(fig, "forecast_03_residuals.png")

    # Future forecast: refit on all 25 days ---------------------------------
    future_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    future_predictions = _predict_all(_fit_all(series), series, horizon)

    future_frame = pd.DataFrame({"date": future_dates})
    for name, pred in future_predictions.items():
        future_frame[name] = np.round(pred, 3)
    future_members = [name for name in ensemble_members if name in future_predictions]
    if future_members:
        matrix = np.vstack([future_predictions[name] for name in future_members])
        weight_vector = np.array([weights[name] for name in future_members])
        weight_vector = weight_vector / weight_vector.sum()
        point = np.average(matrix, axis=0, weights=weight_vector)
        uncertainty = np.std(matrix, axis=0)
        future_frame["ensemble_forecast_c"] = np.round(point, 3)
        future_frame["ensemble_std_c"] = np.round(uncertainty, 3)
        future_frame["lower_95pct_c"] = np.round(point - 1.96 * uncertainty, 3)
        future_frame["upper_95pct_c"] = np.round(point + 1.96 * uncertainty, 3)
    save_csv(future_frame, "forecast_next_7_days.csv", root=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(series.index, series.values, color="black", lw=1.8, label="Observed")
    if "ensemble_forecast_c" in future_frame:
        ax.plot(future_dates, future_frame["ensemble_forecast_c"], color="#c44e52",
                marker="o", lw=2, label="Ensemble forecast")
        ax.fill_between(
            future_dates, future_frame["lower_95pct_c"], future_frame["upper_95pct_c"],
            color="#c44e52", alpha=0.18, label="±1.96 SD across models",
        )
    ax.axvline(series.index[-1], color="grey", linestyle="--", lw=1)
    ax.set_title("7-day global temperature forecast (ensemble of models)")
    ax.set_ylabel("°C")
    ax.legend(loc="upper left", fontsize=9)
    save_fig(fig, "forecast_04_future_ensemble.png")

    return {
        "best_model": best_model,
        "best_rmse": float(metrics.iloc[0]["RMSE"]),
        "best_mae": float(metrics.iloc[0]["MAE"]),
        "n_models": int(len(metrics)),
        "models": metrics["model"].tolist(),
        "ensemble_members": ensemble_members,
        "test_window": f"{test.index[0].date()} to {test.index[-1].date()}",
        "forecast_start": str(future_dates[0].date()),
        "forecast_end": str(future_dates[-1].date()),
        "forecast_mean": float(future_frame.get("ensemble_forecast_c", pd.Series([np.nan])).mean()),
    }
