"""Load the raw Seoul Bike CSV into a clean, typed frame with canonical column names."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH

# The raw file is Latin-1 encoded ("Temperature(°C)").
RAW_COLUMNS = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind_speed",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point",
    "Solar Radiation (MJ/m2)": "solar_radiation",
    "Rainfall(mm)": "rainfall",
    "Snowfall (cm)": "snowfall",
    "Seasons": "season",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read, rename, type and validate the raw dataset."""
    if not Path(path).exists():
        raise FileNotFoundError(f"dataset not found at {path}")

    frame = pd.read_csv(path, encoding="latin-1")
    unknown = set(frame.columns) - set(RAW_COLUMNS)
    absent = set(RAW_COLUMNS) - set(frame.columns)
    if unknown or absent:
        raise ValueError(f"unexpected schema: unknown={sorted(unknown)} missing={sorted(absent)}")

    frame = frame.rename(columns=RAW_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"], format="%d/%m/%Y")
    frame["is_holiday"] = frame["holiday"].eq("Holiday").astype(int)
    frame["is_functioning"] = frame["functioning_day"].eq("Yes")

    if frame.isna().any().any():
        raise ValueError("dataset contains missing values")
    if not frame["hour"].between(0, 23).all():
        raise ValueError("hour outside 0-23")
    if frame.duplicated(["date", "hour"]).any():
        raise ValueError("duplicate (date, hour) rows")

    return frame.sort_values(["date", "hour"]).reset_index(drop=True)
