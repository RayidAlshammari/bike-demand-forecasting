"""Figures for the README: model comparison, the last backtest weeks, feature importance."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.pipeline.models import CANDIDATES  # noqa: E402

INK = "#1f2937"
MUTED = "#9ca3af"
ACCENT = "#0f766e"
ACTUAL = "#1f2937"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)


def write_figures(out_dir: Path, results: dict, best_key: str, feature_names, importance) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model comparison (backtest RMSE, lower is better).
    order = sorted(results, key=lambda k: results[k].metrics["rmse"], reverse=True)
    labels = ["Baseline: hour x day-type mean" if k == "baseline" else CANDIDATES[k].label for k in order]
    rmse = [results[k].metrics["rmse"] for k in order]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [ACCENT if k == best_key else MUTED for k in order]
    bars = ax.barh(labels, rmse, color=colors)
    for bar, k in zip(bars, order):
        m = results[k].metrics
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                f"RMSE {m['rmse']:.0f}  ·  R² {m['r2']:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Backtest RMSE (bikes per hour, lower is better)")
    ax.set_xlim(0, max(rmse) * 1.45)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Last two backtest weeks: actual vs forecast.
    pred = results[best_key].predictions
    last = pred[pred["date"] >= pred["date"].max() - np.timedelta64(13, "D")].copy()
    last["ts"] = last["date"] + last["hour"].astype("timedelta64[h]")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(last["ts"], last["actual"], color=ACTUAL, lw=1.1, label="Actual")
    ax.plot(last["ts"], last["predicted"], color=ACCENT, lw=1.3, alpha=0.9, label="Forecast (model trained on earlier weeks only)")
    ax.set_ylabel("Rented bikes per hour")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "backtest_last_two_weeks.png", dpi=160)
    plt.close(fig)

    # 3. Permutation importance on the final backtest week.
    mean = importance.importances_mean
    top = np.argsort(mean)[-10:]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(np.array(feature_names)[top], mean[top], xerr=importance.importances_std[top],
            color=ACCENT, ecolor=MUTED)
    ax.set_xlabel("RMSE increase when the feature is shuffled")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=160)
    plt.close(fig)
