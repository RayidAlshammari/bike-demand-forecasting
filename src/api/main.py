"""FastAPI service for hourly bike demand forecasts.

    uvicorn src.api.main:app --port 8000      # docs at /docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response

from src.api.metrics import MODEL_INFO, MetricsMiddleware, metrics_response, record_forecasts
from src.api.predictor import DemandPredictor
from src.api.schemas import BatchRequest, BatchResponse, ForecastResponse, Health, HourConditions
from src.config import MODEL_CARD_PATH, MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast: if the model or its card is missing or inconsistent, the
    # service does not start, instead of answering every request with a 500.
    app.state.predictor = DemandPredictor(MODEL_PATH, MODEL_CARD_PATH)
    MODEL_INFO.labels(app.state.predictor.card["model"], app.state.predictor.card["version"]).set(1)
    yield


app = FastAPI(
    title="Seoul Bike Demand Forecaster",
    description="Hourly rental demand forecasts from date, hour and weather. "
                "Gradient boosting with a Poisson loss, served with ONNX Runtime.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(MetricsMiddleware)


def predictor(request: Request) -> DemandPredictor:
    return request.app.state.predictor


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health", response_model=Health, tags=["service"])
def health(request: Request) -> Health:
    return Health(status="ok", model_version=predictor(request).version)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus scrape endpoint."""
    return metrics_response()


@app.get("/model", tags=["service"])
def model_card(request: Request) -> dict:
    """The model card: features, training data range and backtest results."""
    return predictor(request).card


@app.post("/predict", response_model=ForecastResponse, tags=["forecast"])
def predict(hour: HourConditions, request: Request) -> ForecastResponse:
    p = predictor(request)
    forecast = p.predict([hour.model_dump()])[0]
    record_forecasts([forecast])
    return ForecastResponse(model_version=p.version, **forecast)


@app.post("/predict/batch", response_model=BatchResponse, tags=["forecast"])
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    p = predictor(request)
    forecasts = p.predict([h.model_dump() for h in batch.hours])
    record_forecasts(forecasts)
    return BatchResponse(
        model_version=p.version,
        forecasts=forecasts,
        total_rentals=sum(f["predicted_rentals"] for f in forecasts),
    )
