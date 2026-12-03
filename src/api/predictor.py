"""Loads the ONNX model and its card, and turns request rows into forecasts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as rt
import pandas as pd

from src.features import FEATURE_COLUMNS, build_features


class DemandPredictor:
    def __init__(self, model_path: Path, card_path: Path):
        self.card = json.loads(Path(card_path).read_text())
        if self.card["features"] != FEATURE_COLUMNS:
            raise RuntimeError("model card features do not match src/features.py; retrain the model")
        self.session = rt.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.card["onnx_input"]
        self.output_transform = self.card["output_transform"]
        expected = self.session.get_inputs()[0].shape[1]
        if expected != len(FEATURE_COLUMNS):
            raise RuntimeError(f"ONNX model expects {expected} features, code builds {len(FEATURE_COLUMNS)}")

    @property
    def version(self) -> str:
        return f"{self.card['model']}-{self.card['version']}"

    def predict(self, rows: list[dict]) -> list[dict]:
        frame = pd.DataFrame(rows)
        open_mask = frame["is_functioning"].astype(bool).to_numpy()
        counts = np.zeros(len(frame), dtype=np.int64)
        if open_mask.any():
            X = build_features(frame[open_mask]).to_numpy(dtype=np.float32)
            raw = self.session.run(None, {self.input_name: X})[0].ravel().astype(np.float64)
            values = np.exp(raw) if self.output_transform == "exp" else raw
            counts[open_mask] = np.rint(np.clip(values, 0, None)).astype(np.int64)
        return [
            {"predicted_rentals": int(c), "service_closed": not bool(o)}
            for c, o in zip(counts, open_mask)
        ]
