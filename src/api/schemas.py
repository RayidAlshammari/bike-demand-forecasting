"""Request and response models. Ranges follow what the training data covers."""
from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
    "date": "2018-07-12",
    "hour": 18,
    "temperature": 27.5,
    "humidity": 55,
    "wind_speed": 1.8,
    "visibility": 1800,
    "solar_radiation": 0.9,
    "rainfall": 0.0,
    "snowfall": 0.0,
    "is_holiday": False,
    "is_functioning": True,
}


class HourConditions(BaseModel):
    """One hour to forecast: when it is, the weather, and whether the service runs."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    date: dt.date = Field(description="Calendar date. Season, month and weekday are derived from it.")
    hour: int = Field(ge=0, le=23, description="Hour of day, 0-23")
    temperature: float = Field(ge=-30, le=45, description="Air temperature, °C")
    humidity: float = Field(ge=0, le=100, description="Relative humidity, %")
    wind_speed: float = Field(ge=0, le=20, description="Wind speed, m/s")
    visibility: float = Field(ge=0, le=2000, description="Visibility, in units of 10 m (2000 = 20 km)")
    solar_radiation: float = Field(ge=0, le=5, description="Solar radiation, MJ/m²")
    rainfall: float = Field(ge=0, le=50, description="Rainfall, mm")
    snowfall: float = Field(ge=0, le=10, description="Snowfall, cm")
    is_holiday: bool = Field(default=False, description="Public holiday")
    is_functioning: bool = Field(default=True, description="False when the rental service is closed")


class Forecast(BaseModel):
    predicted_rentals: int = Field(description="Expected bikes rented in this hour")
    service_closed: bool = Field(description="True when demand is zero because the service is closed")


class ForecastResponse(Forecast):
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hours: list[HourConditions] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    model_version: str
    forecasts: list[Forecast]
    total_rentals: int


class Health(BaseModel):
    status: str
    model_version: str
