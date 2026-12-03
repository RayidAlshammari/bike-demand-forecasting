<div align="center">

# Seoul Bike Demand Forecasting

**Hourly bike-rental forecasts from date, hour and weather, evaluated the way they would be used: forecasting weeks the model has never seen.**

[![CI](https://github.com/RayidAlshammari/bike-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/RayidAlshammari/bike-demand-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.19-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

[Results](#results) • [Evaluation](#how-the-model-is-evaluated) • [API](#api) • [Quick start](#quick-start) • [Design decisions](#design-decisions) • [Limits](#limits)

</div>

---

## Results

Twelve-week rolling backtest (8 Sep – 30 Nov 2018). Each week is forecast by a model trained only on the weeks before it.

| | Backtest R² | RMSE (bikes/hour) | MAE (bikes/hour) |
|---|---|---|---|
| **Gradient boosting, Poisson loss (served)** | **0.887** | **204.5** | **131.4** |
| MLP 128-64-32 (v1 architecture) | 0.839 | 243.4 | 159.3 |
| Baseline: average for the same hour and day type | 0.479 | 438.4 | 318.0 |

- **53% lower RMSE than the baseline** and **16% lower than the v1 neural network**, on the same weeks.
- The served ONNX model matches scikit-learn to within a **2.5 × 10⁻⁶** relative error on all 8,465 training hours, checked on every training run.
- 16 automated tests cover the features, the API and the committed model; CI also builds and probes the Docker image.

![Actual vs forecast, last two backtest weeks](reports/figures/backtest_last_two_weeks.png)

## Why v2 reports a lower R² than v1

v1 reported **R² 0.926** from a random 75/25 split. The rows are consecutive hours, so a random split trains on 8:00 and 10:00 and then "predicts" 9:00 of the same day. That is interpolation, not forecasting.

The served v2 model scores **R² 0.941** on that same kind of random split, and **0.887** in the backtest. The backtest is the number to trust: it is what you get when you forecast next week from the past. Both numbers are written to [`models/model_card.json`](models/model_card.json) on every run, so the gap stays visible.

## How the model is evaluated

```mermaid
flowchart LR
    A[Weeks 1..k-1] -->|train| M[Model]
    M -->|forecast| B[Week k]
    B -->|score, then k = k+1| A
```

- **Rolling origin, expanding window:** 12 weekly folds. Every candidate model and the baseline are scored on the same folds.
- **Closed-service hours are excluded:** on non-functioning days rentals are zero by definition. The API returns 0 for them without calling the model, so scoring them would only inflate the metrics.
- **Model selection:** lowest pooled RMSE across all folds.

![Backtest RMSE per candidate](reports/figures/model_comparison.png)

The weekly errors in [`reports/metrics.json`](reports/metrics.json) show where the model struggles. The hardest week (29 Sep – 5 Oct) has full-day service outages on 30 Sep, 2 Oct and 4 Oct and a public holiday on 3 Oct, so demand changes sharply from one day to the next.

### What drives the forecast

![Permutation importance on the last backtest week](reports/figures/feature_importance.png)

Hour of day dominates, followed by the commuting-peak flag and humidity, which stands in for rain and heat. Importance is measured by shuffling each feature on the last backtest week and recording the rise in RMSE.

## Features

All features come from one function, [`src/features.py`](src/features.py), which both training and the API call. v1 kept two hand-written copies of this logic, one in the pipeline and one in the API, and they had to be kept in sync by hand.

| Group | Features |
|---|---|
| Weather | temperature, humidity, wind speed, visibility, solar radiation, rainfall, snowfall, `is_raining` |
| Time of day | `hour` plus `hour_sin` / `hour_cos` (so 23:00 and 00:00 are neighbours), `is_peak_hour` (8, 18, 19) |
| Calendar | `month_sin` / `month_cos`, `day_of_week`, `is_weekend`, `is_holiday`, `is_day_off`, season one-hot |

The API derives season, month and weekday from the date, so a request cannot ask about "July in winter". A test checks that the derived season matches the dataset's own label on all 8,760 rows.

## API

```bash
make serve            # http://127.0.0.1:8000/docs
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness, plus the loaded model version |
| `GET` | `/model` | Model card: features, training range, backtest and baseline results |
| `POST` | `/predict` | One hour |
| `POST` | `/predict/batch` | Up to 1,000 hours, with the total |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "date": "2018-07-12", "hour": 18,
  "temperature": 27.5, "humidity": 55, "wind_speed": 1.8, "visibility": 1800,
  "solar_radiation": 0.9, "rainfall": 0, "snowfall": 0,
  "is_holiday": false, "is_functioning": true
}'
```

```json
{"predicted_rentals": 3077, "service_closed": false, "model_version": "hgb_poisson-2026.12.03"}
```

Inputs are validated against the ranges in the training data. Out-of-range values or unknown fields return `422` with the reason. The service refuses to start if the model is missing or its feature list does not match the code.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install          # pinned training + serving + test dependencies
make train            # backtest 5 candidates (~2.5 min), export ONNX, write model card and figures
make test             # 16 tests
make serve
```

Docker (serving image only: API code and the ONNX model, no training code or data):

```bash
make docker-build && make docker-run
```

## Project structure

```
├── src/
│   ├── features.py           # single source of truth for feature engineering
│   ├── config.py             # paths and constants
│   ├── pipeline/             # training only (not shipped in the Docker image)
│   │   ├── data_ingestion.py # load, rename, type and validate the raw CSV
│   │   ├── models.py         # the 5 candidate models
│   │   ├── evaluate.py       # rolling backtest, baseline, metrics
│   │   ├── train.py          # compare → select → retrain → export ONNX → verify → model card
│   │   └── report.py         # README figures
│   └── api/
│       ├── main.py           # FastAPI app: /health, /model, /predict, /predict/batch
│       ├── predictor.py      # ONNX Runtime session + output transform
│       └── schemas.py        # Pydantic request/response models with validated ranges
├── models/                   # model.onnx + model_card.json (written by training)
├── reports/                  # metrics.json + figures (written by training)
├── tests/                    # features, API, committed model
├── notebooks/                # exploratory data analysis
└── data/raw/SeoulBikeData.csv
```

## Design decisions

| Decision | Why |
|---|---|
| Rolling backtest instead of a random split | Consecutive hours leak across a random split. The backtest measures real forecasting skill. |
| Poisson loss | Rentals are non-negative counts whose spread grows with the level. Poisson fits that shape and beat squared error in the backtest. |
| Gradient boosting over the v1 MLP | Lower error on every metric, and about 13 s to backtest against 75 s for the MLP. |
| One shared feature module | Removes training/serving skew by construction. |
| ONNX export with a parity check | The serving image needs only ONNX Runtime, not scikit-learn. Training fails if the ONNX output drifts from scikit-learn. |
| `exp` applied after ONNX | A Poisson model's ONNX graph returns the log of the expected count. The model card records the transform, and the API applies it. |
| Pinned dependencies, `protobuf < 5` | protobuf 5+ rejects the boolean node attributes that skl2onnx writes for tree models. Pinning keeps exports reproducible. |
| Fail-fast startup | A service without a valid model should not start, instead of answering every request with a 500. |

## Limits

- **One year of data** (Dec 2017 – Nov 2018): each season appears once, so seasonal effects rest on a single year.
- **Weather is an input, not a forecast:** in production the inputs would come from a weather forecast, whose own error would add to the model's.
- **No recent-demand features:** lags such as "same hour yesterday" would likely improve short-term accuracy, but the API would then need live rental counts.
- **Holidays are a flag:** multi-day holidays and outage days remain the hardest hours to forecast.

## Roadmap

- Lag features behind an optional history input to the API.
- Prediction intervals from quantile gradient boosting.
- Drift monitoring that compares live inputs with the training distribution.

## Data

[Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), UCI Machine Learning Repository, 8,760 hourly records, licensed CC BY 4.0. Introduced in V E Sathishkumar, Jangwoo Park and Yongyun Cho, *Using data mining techniques for bike sharing demand prediction in metropolitan city* (2020).

## Author

**Rayid Alshammari**: data preparation, feature engineering, model development and evaluation, ONNX serving, and API. [GitHub](https://github.com/RayidAlshammari) · [LinkedIn](https://www.linkedin.com/in/rayid-al-shammari-337272293/)
