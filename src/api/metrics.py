"""Prometheus metrics for the API: traffic, latency, errors and the forecasts themselves."""
from __future__ import annotations

import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

REQUESTS = Counter(
    "bike_api_requests_total", "HTTP requests handled", ["method", "path", "status"]
)
LATENCY = Histogram(
    "bike_api_request_duration_seconds", "HTTP request latency", ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
FORECASTS = Counter(
    "bike_api_forecasts_total", "Hours forecast, split by whether the service was open", ["service"]
)
PREDICTED = Histogram(
    "bike_api_predicted_rentals", "Predicted rentals per forecast hour (open hours only)",
    buckets=(0, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000),
)
MODEL_INFO = Gauge("bike_api_model_info", "Loaded model, value is always 1", ["model", "version"])

# Only known routes become label values, so a scan of random URLs cannot
# blow up the number of time series.
KNOWN_PATHS = {"/", "/health", "/model", "/predict", "/predict/batch", "/metrics", "/docs", "/openapi.json"}


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path if request.url.path in KNOWN_PATHS else "other"
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
            REQUESTS.labels(request.method, path, str(status)).inc()


def record_forecasts(forecasts: list[dict]) -> None:
    for f in forecasts:
        if f["service_closed"]:
            FORECASTS.labels("closed").inc()
        else:
            FORECASTS.labels("open").inc()
            PREDICTED.observe(f["predicted_rentals"])


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
