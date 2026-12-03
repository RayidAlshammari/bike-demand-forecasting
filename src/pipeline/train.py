"""Training pipeline: compare candidates in a rolling backtest, retrain the winner
on all data, export it to ONNX, verify the export, and write the model card.

    python -m src.pipeline.train                      # full run
    python -m src.pipeline.train --only hgb_poisson --weeks 2 --output-dir /tmp/run   # smoke run
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as rt
import sklearn
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.config import BACKTEST_WEEKS, BASE_DIR, RANDOM_STATE
from src.features import FEATURE_COLUMNS, build_features
from src.pipeline.data_ingestion import load_raw
from src.pipeline.evaluate import profile_baseline, regression_metrics, rolling_backtest, weekly_folds
from src.pipeline.models import CANDIDATES

ONNX_INPUT_NAME = "features"


def apply_output_transform(raw: np.ndarray, transform: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64).ravel()
    return np.exp(raw) if transform == "exp" else raw


def export_onnx(model, X, transform: str, path: Path) -> float:
    """Write the ONNX model and return the largest relative gap to scikit-learn."""
    onnx_model = to_onnx(
        model,
        initial_types=[(ONNX_INPUT_NAME, FloatTensorType([None, X.shape[1]]))],
    )
    path.write_bytes(onnx_model.SerializeToString())

    session = rt.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    onnx_pred = apply_output_transform(
        session.run(None, {ONNX_INPUT_NAME: X.to_numpy(dtype=np.float32)})[0], transform
    )
    sk_pred = model.predict(X)
    return float(np.max(np.abs(onnx_pred - sk_pred) / np.maximum(np.abs(sk_pred), 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weeks", type=int, default=BACKTEST_WEEKS, help="backtest weeks")
    parser.add_argument("--only", nargs="*", choices=sorted(CANDIDATES), help="limit candidates")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR, help="where models/ and reports/ go")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    model_dir = args.output_dir / "models"
    report_dir = args.output_dir / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print("== Seoul bike demand: training pipeline ==")
    frame = load_raw()
    X = build_features(frame)
    y = frame["rented_bike_count"].to_numpy()
    functioning = frame["is_functioning"].to_numpy()
    print(f"rows={len(frame)}  functioning={functioning.sum()}  features={X.shape[1]}  "
          f"range={frame['date'].min().date()}..{frame['date'].max().date()}")

    # 1. Backtest every candidate on the same weekly folds.
    results = {}
    t0 = time.time()
    results["baseline"] = rolling_backtest(frame, X, profile_baseline(frame, X), args.weeks)
    print(f"  {'baseline':14s} {fmt(results['baseline'].metrics)}")
    keys = args.only or list(CANDIDATES)
    for key in keys:
        cand = CANDIDATES[key]
        start = time.time()

        def fit_predict(train, test, cand=cand):
            model = cand.build().fit(X[train], y[train])
            return model.predict(X[test])

        results[key] = rolling_backtest(frame, X, fit_predict, args.weeks)
        print(f"  {key:14s} {fmt(results[key].metrics)}  ({time.time() - start:.0f}s)")

    best_key = min(keys, key=lambda k: results[k].metrics["rmse"])
    best = CANDIDATES[best_key]
    print(f"selected: {best_key} ({best.label})  backtest took {time.time() - t0:.0f}s")

    # 2. How optimistic a random split would have been for the same model.
    idx = np.flatnonzero(functioning)
    tr, te = train_test_split(idx, test_size=0.25, random_state=RANDOM_STATE)
    random_split = regression_metrics(y[te], best.build().fit(X.iloc[tr], y[tr]).predict(X.iloc[te]))

    # 3. Retrain the winner on every functioning hour and export it.
    final = best.build().fit(X[functioning], y[functioning])
    max_rel_gap = export_onnx(final, X[functioning], best.output_transform, model_dir / "model.onnx")
    if max_rel_gap > 1e-3:
        raise RuntimeError(f"ONNX export does not match scikit-learn (max relative gap {max_rel_gap:.2e})")
    print(f"ONNX export verified on {functioning.sum()} rows, max relative gap {max_rel_gap:.1e}")

    folds = weekly_folds(frame["date"], args.weeks)
    card = {
        "model": best_key,
        "label": best.label,
        "version": datetime.now(timezone.utc).strftime("%Y.%m.%d"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURE_COLUMNS,
        "onnx_input": ONNX_INPUT_NAME,
        "output_transform": best.output_transform,
        "training_rows": int(functioning.sum()),
        "data_range": [frame["date"].min().date().isoformat(), frame["date"].max().date().isoformat()],
        "evaluation": {
            "method": f"rolling-origin backtest, {len(folds)} weekly folds, expanding window, functioning hours",
            "test_period": [folds[0][0].date().isoformat(), (folds[-1][1] - np.timedelta64(1, "D")).date().isoformat()],
            "backtest": round_dict(results[best_key].metrics),
            "random_split_reference": round_dict(random_split),
            "candidates": {k: round_dict(v.metrics) for k, v in results.items()},
        },
        "onnx_max_relative_gap": max_rel_gap,
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "onnxruntime": rt.__version__},
    }
    (model_dir / "model_card.json").write_text(json.dumps(card, indent=2))
    (report_dir / "metrics.json").write_text(json.dumps({
        "candidates": {k: round_dict(v.metrics) for k, v in results.items()},
        "weekly": {k: v.weekly for k, v in results.items()},
        "random_split_reference": round_dict(random_split),
    }, indent=2))
    print(f"wrote {model_dir / 'model.onnx'} and {model_dir / 'model_card.json'}")

    if not args.no_figures:
        from src.pipeline.report import write_figures

        last_start, last_end = folds[-1]
        train_mask = (frame["date"] < last_start).to_numpy() & functioning
        test_mask = ((frame["date"] >= last_start) & (frame["date"] < last_end)).to_numpy() & functioning
        model = best.build().fit(X[train_mask], y[train_mask])
        importance = permutation_importance(
            model, X[test_mask], y[test_mask], scoring="neg_root_mean_squared_error",
            n_repeats=10, random_state=RANDOM_STATE,
        )
        write_figures(report_dir / "figures", results, best_key, X.columns, importance)
        print(f"wrote figures to {report_dir / 'figures'}")


def round_dict(d: dict) -> dict:
    return {k: round(v, 4 if k == "r2" else 1) for k, v in d.items()}


def fmt(m: dict) -> str:
    return f"R2={m['r2']:.3f}  RMSE={m['rmse']:.1f}  MAE={m['mae']:.1f}"


if __name__ == "__main__":
    main()
