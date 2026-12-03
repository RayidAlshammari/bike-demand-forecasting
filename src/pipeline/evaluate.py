"""Evaluation: rolling-origin backtest, a seasonal-profile baseline, and metrics.

Why a backtest and not a random split: rows are consecutive hours. A random
split puts 9:00 in the test set and 8:00 and 10:00 of the same day in the
training set, so the model is scored on interpolation it will never get in
production. The backtest forecasts each week using only the past.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.clip(y_pred, 0, None)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


@dataclass
class BacktestResult:
    metrics: dict[str, float]
    weekly: list[dict] = field(default_factory=list)
    predictions: pd.DataFrame | None = None


def weekly_folds(dates: pd.Series, weeks: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The last `weeks` whole weeks of the data, oldest first."""
    end = dates.max().normalize() + pd.Timedelta(days=1)
    starts = [end - pd.Timedelta(weeks=k) for k in range(weeks, 0, -1)]
    return [(s, s + pd.Timedelta(weeks=1)) for s in starts]


def rolling_backtest(frame: pd.DataFrame, X: pd.DataFrame, fit_predict, weeks: int) -> BacktestResult:
    """Expanding-window backtest on functioning hours.

    `fit_predict(train_mask, test_mask)` returns predictions for the test rows.
    Non-functioning hours are excluded: the service is closed, demand is zero
    by definition, and the API returns 0 for them without calling the model.
    """
    functioning = frame["is_functioning"].to_numpy()
    y = frame["rented_bike_count"].to_numpy()
    rows, weekly = [], []
    for start, end in weekly_folds(frame["date"], weeks):
        train = (frame["date"] < start).to_numpy() & functioning
        test = ((frame["date"] >= start) & (frame["date"] < end)).to_numpy() & functioning
        if not test.any():
            continue
        pred = np.clip(fit_predict(train, test), 0, None)
        weekly.append({"week_start": start.date().isoformat(), **regression_metrics(y[test], pred)})
        rows.append(pd.DataFrame({
            "date": frame.loc[test, "date"].to_numpy(),
            "hour": frame.loc[test, "hour"].to_numpy(),
            "actual": y[test],
            "predicted": pred,
        }))
    predictions = pd.concat(rows, ignore_index=True)
    return BacktestResult(
        metrics=regression_metrics(predictions["actual"], predictions["predicted"]),
        weekly=weekly,
        predictions=predictions,
    )


def profile_baseline(frame: pd.DataFrame, X: pd.DataFrame):
    """Mean demand for the same hour and day type (work day vs day off) in the past."""
    keys = pd.DataFrame({"hour": X["hour"].astype(int), "day_off": X["is_day_off"].astype(int)})
    y = frame["rented_bike_count"]

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        profile = y[train].groupby([keys["hour"][train], keys["day_off"][train]]).mean()
        index = pd.MultiIndex.from_frame(keys[test])
        return profile.reindex(index).fillna(y[train].mean()).to_numpy()

    return fit_predict
