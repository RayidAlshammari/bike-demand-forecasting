"""The committed ONNX model must be consistent with the code and the data."""
import json

import numpy as np
import onnxruntime as rt

from src.config import MODEL_CARD_PATH, MODEL_PATH
from src.features import FEATURE_COLUMNS, build_features
from src.pipeline.data_ingestion import load_raw
from src.pipeline.evaluate import regression_metrics


def test_model_card_matches_feature_code():
    card = json.loads(MODEL_CARD_PATH.read_text())
    assert card["features"] == FEATURE_COLUMNS
    assert card["onnx_max_relative_gap"] < 1e-3


def test_onnx_model_reproduces_the_training_fit():
    card = json.loads(MODEL_CARD_PATH.read_text())
    raw = load_raw()
    raw = raw[raw["is_functioning"]]
    session = rt.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    out = session.run(None, {card["onnx_input"]: build_features(raw).to_numpy(np.float32)})[0].ravel()
    pred = np.exp(out) if card["output_transform"] == "exp" else out
    # In-sample fit is a consistency check, not a quality claim: quality is the backtest.
    assert regression_metrics(raw["rented_bike_count"].to_numpy(), pred)["r2"] > 0.95
