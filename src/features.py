"""Feature engineering shared by training and serving.

This module is the single source of truth for turning one hour of context
(date, hour, weather, holiday flag) into the model's input vector. The training
pipeline and the API both call `build_features`, so the two can never drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Seasons as the dataset labels them (Dec-Feb winter, Mar-May spring, ...).
SEASON_BY_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}

# Commuting peaks visible in the hourly demand profile.
PEAK_HOURS = (8, 18, 19)

WEATHER_COLUMNS = [
    "temperature",      # °C
    "humidity",         # %
    "wind_speed",       # m/s
    "visibility",       # units of 10 m
    "solar_radiation",  # MJ/m2
    "rainfall",         # mm
    "snowfall",         # cm
]

FEATURE_COLUMNS = [
    *WEATHER_COLUMNS,
    "hour",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "is_day_off",
    "is_peak_hour",
    "is_raining",
    "season_winter",
    "season_spring",
    "season_summer",
    "season_autumn",
]

INPUT_COLUMNS = ["date", "hour", *WEATHER_COLUMNS, "is_holiday"]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model input matrix (float32, columns in FEATURE_COLUMNS order).

    `frame` needs the columns in INPUT_COLUMNS: `date` (anything pandas can
    parse as a date), `hour` (0-23), the weather columns, and `is_holiday`.
    """
    missing = [c for c in INPUT_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")

    date = pd.to_datetime(frame["date"])
    hour = frame["hour"].astype(int)
    month = date.dt.month
    day_of_week = date.dt.dayofweek
    is_weekend = (day_of_week >= 5).astype(int)
    is_holiday = frame["is_holiday"].astype(int)
    season = month.map(SEASON_BY_MONTH)

    features = pd.DataFrame(index=frame.index)
    for column in WEATHER_COLUMNS:
        features[column] = frame[column].astype(float)
    features["hour"] = hour
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["month_sin"] = np.sin(2 * np.pi * month / 12)
    features["month_cos"] = np.cos(2 * np.pi * month / 12)
    features["day_of_week"] = day_of_week
    features["is_weekend"] = is_weekend
    features["is_holiday"] = is_holiday
    features["is_day_off"] = (is_weekend | is_holiday).astype(int)
    features["is_peak_hour"] = hour.isin(PEAK_HOURS).astype(int)
    features["is_raining"] = (frame["rainfall"].astype(float) > 0).astype(int)
    for name in ("winter", "spring", "summer", "autumn"):
        features[f"season_{name}"] = (season == name).astype(int)

    return features[FEATURE_COLUMNS].astype(np.float32)
