import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS, SEASON_BY_MONTH, build_features
from src.pipeline.data_ingestion import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_dataset_loads_clean(raw):
    assert len(raw) == 8760
    assert raw["date"].is_monotonic_increasing
    assert raw["hour"].between(0, 23).all()


def test_season_is_derived_exactly_as_the_dataset_labels_it(raw):
    derived = raw["date"].dt.month.map(SEASON_BY_MONTH)
    assert (derived == raw["season"].str.lower()).all()


def test_feature_matrix_shape_order_and_type(raw):
    X = build_features(raw)
    assert list(X.columns) == FEATURE_COLUMNS
    assert X.dtypes.eq(np.float32).all()
    assert not X.isna().any().any()


def test_cyclical_encodings_lie_on_the_unit_circle(raw):
    X = build_features(raw)
    assert np.allclose(X["hour_sin"] ** 2 + X["hour_cos"] ** 2, 1, atol=1e-5)
    assert np.allclose(X["month_sin"] ** 2 + X["month_cos"] ** 2, 1, atol=1e-5)


def test_day_off_covers_weekends_and_holidays():
    rows = pd.DataFrame({
        "date": ["2018-07-14", "2018-07-16", "2018-08-15"],  # Saturday, Monday, Wednesday public holiday
        "hour": [10, 10, 10],
        "temperature": 25.0, "humidity": 50.0, "wind_speed": 1.0, "visibility": 2000.0,
        "solar_radiation": 1.0, "rainfall": 0.0, "snowfall": 0.0,
        "is_holiday": [0, 0, 1],
    })
    X = build_features(rows)
    assert X["is_day_off"].tolist() == [1, 0, 1]
    assert X["is_weekend"].tolist() == [1, 0, 0]


def test_missing_input_column_is_rejected():
    with pytest.raises(ValueError, match="missing input columns"):
        build_features(pd.DataFrame({"date": ["2018-07-14"], "hour": [10]}))
