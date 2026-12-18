"""Central configuration for the Weather Trend Forecasting tech assessment.

All paths are relative to this file so the project can be cloned and run from
any working directory.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
MAPS_DIR = OUTPUT_DIR / "maps"

RAW_CSV = DATA_DIR / "Global Weather Repository.csv"
CLEAN_CSV = OUTPUT_DIR / "cleaned_weather.csv"
FORECAST_CSV = OUTPUT_DIR / "forecast_next_7_days.csv"
REPORT_MD = OUTPUT_DIR / "REPORT.md"

# Column names (the Kaggle schema uses ``lastupdated``; the public mirror uses
# ``last_updated`` -- both are normalised to DATE_COL in src/data_loader.py).
DATE_COL = "last_updated"
TARGET = "temperature_celsius"
SECONDARY_TARGET = "precip_mm"
AIR_QUALITY_COLS = [
    "air_quality_Carbon_Monoxide",
    "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide",
    "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5",
    "air_quality_PM10",
    "air_quality_us-epa-index",
    "air_quality_gb-defra-index",
]

NUMERIC_FEATURES = [
    "temperature_celsius",
    "feels_like_celsius",
    "wind_kph",
    "wind_degree",
    "pressure_mb",
    "precip_mm",
    "humidity",
    "cloud",
    "visibility_km",
    "uv_index",
    "gust_kph",
    "moon_illumination",
    "latitude",
    "longitude",
] + AIR_QUALITY_COLS

# Redundant imperial-unit columns are dropped during cleaning: the metric
# columns already carry the same information and double-counting them would
# distort correlation / feature-importance results.
REDUNDANT_COLUMNS = [
    "temperature_fahrenheit",
    "feels_like_fahrenheit",
    "wind_mph",
    "gust_mph",
    "precip_in",
    "pressure_in",
    "visibility_miles",
]

RANDOM_STATE = 42
TEST_SIZE = 5          # days held out for the time-series backtest
HORIZON = 7            # days to forecast into the future
SEASONAL_PERIOD = 7    # weekly seasonality

# Verbatim from https://www.pmaccelerator.io/about-us (see README for context).
PM_MISSION = (
    "By making industry-leading tools and education available to individuals "
    "from all backgrounds, we level the playing field for future PM leaders."
)
PM_MISSION_SOURCE = "https://www.pmaccelerator.io/about-us"
PM_MISSION_EXTRA = (
    "PM Accelerator grants aspiring and experienced PMs what they need most - "
    "Access: industry leaders, the right PM ecosystem, and AI product "
    "management skills."
)
