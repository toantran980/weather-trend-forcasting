"""Run the complete weather-analytics pipeline in one command.

Usage:
    python run_all.py
    python run_all.py --data path/to/GlobalWeatherRepository.csv --test-size 5
"""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime

from statsmodels.tools.sm_exceptions import ConvergenceWarning, EstimationWarning

from config import HORIZON, RAW_CSV, TEST_SIZE
from src.advanced import run_advanced_analysis
from src.anomaly import run_anomaly_detection
from src.data_loader import build_daily_series, clean_data, load_raw, persist_clean_data
from src.eda import run_eda
from src.forecasting import run_forecasting
from src.report import build_report
from src.utils import ensure_dirs, save_json, set_style


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(RAW_CSV), help="Path to the raw Kaggle CSV")
    parser.add_argument("--test-size", type=int, default=TEST_SIZE,
                        help="Number of most-recent days held out for forecasting")
    parser.add_argument("--horizon", type=int, default=HORIZON,
                        help="Number of days to forecast into the future")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # ARIMA grid search on a 20-point series emits harmless convergence notices.
    warnings.filterwarnings("ignore", category=EstimationWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="folium.*")
    ensure_dirs()
    set_style()
    started = datetime.now()

    print("[1/6] Loading raw data ...")
    raw = load_raw(args.data)
    print(f"      {raw.shape[0]} rows x {raw.shape[1]} columns")

    print("[2/6] Cleaning and preprocessing ...")
    clean, cleaning = clean_data(raw)
    persist_clean_data(clean, cleaning)
    print(f"      {cleaning['rows_clean']} rows retained; "
          f"{cleaning['total_values_capped']} outlier values capped")

    daily = build_daily_series(clean)

    print("[3/6] Exploratory data analysis ...")
    eda = run_eda(clean, daily, cleaning)
    save_json(eda, "eda_summary.json")

    print("[4/6] Forecasting backtest and ensemble ...")
    forecast = run_forecasting(daily, test_size=args.test_size, horizon=args.horizon)
    save_json(forecast, "forecast_summary.json")
    print(f"      best model: {forecast['best_model']} (RMSE {forecast['best_rmse']} °C)")

    print("[5/6] Anomaly detection and advanced analyses ...")
    anomalies = run_anomaly_detection(clean)
    save_json(anomalies, "anomaly_summary.json")
    advanced = run_advanced_analysis(clean)

    print("[6/6] Building report ...")
    report_path = build_report()

    save_json({
        "generated_at": started.isoformat(timespec="seconds"),
        "data_file": str(args.data),
        "rows_clean": cleaning["rows_clean"],
        "best_forecast_model": forecast["best_model"],
        "report": report_path,
    }, "run_summary.json")

    print(f"\nDone in {(datetime.now() - started).total_seconds():.1f}s")
    print(f"Report: {report_path}")
    print("Dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
