"""Candidate models compared in the backtest. Every candidate can be exported to ONNX."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sklearn.base import RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


@dataclass(frozen=True)
class Candidate:
    key: str
    label: str
    build: Callable[[], RegressorMixin]
    # Transform to apply to the raw ONNX output to get bike counts.
    # A Poisson model's ONNX graph returns the log of the expected count.
    output_transform: str = "identity"


CANDIDATES: dict[str, Candidate] = {
    c.key: c
    for c in [
        Candidate(
            "ridge",
            "Ridge regression (scaled)",
            lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        ),
        Candidate(
            "mlp",
            "MLP 128-64-32 (v1 architecture, scaled)",
            lambda: make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(128, 64, 32),
                    max_iter=500,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ),
        Candidate(
            "random_forest",
            "Random forest",
            lambda: RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
            ),
        ),
        Candidate(
            "hgb_squared",
            "Gradient boosting, squared error",
            lambda: HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                l2_regularization=1.0, random_state=RANDOM_STATE,
            ),
        ),
        Candidate(
            "hgb_poisson",
            "Gradient boosting, Poisson loss",
            lambda: HistGradientBoostingRegressor(
                loss="poisson", max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                l2_regularization=1.0, random_state=RANDOM_STATE,
            ),
            output_transform="exp",
        ),
    ]
}
