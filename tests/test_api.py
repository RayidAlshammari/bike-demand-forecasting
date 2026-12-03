def test_health_reports_the_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_version"].startswith("hgb_poisson-")


def test_model_card_exposes_backtest_results(client):
    card = client.get("/model").json()
    assert card["evaluation"]["method"].startswith("rolling-origin backtest")
    assert 0 < card["evaluation"]["backtest"]["r2"] <= 1


def test_predict_returns_a_non_negative_count(client, hour):
    r = client.post("/predict", json=hour)
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["predicted_rentals"], int)
    assert body["predicted_rentals"] >= 0
    assert body["service_closed"] is False


def test_closed_service_means_zero_demand(client, hour):
    body = client.post("/predict", json={**hour, "is_functioning": False}).json()
    assert body["predicted_rentals"] == 0
    assert body["service_closed"] is True


def test_summer_evening_peak_beats_winter_night(client, hour):
    peak = client.post("/predict", json=hour).json()["predicted_rentals"]
    night = client.post("/predict", json={
        **hour, "date": "2018-01-16", "hour": 3, "temperature": -8.0,
        "humidity": 40, "solar_radiation": 0.0,
    }).json()["predicted_rentals"]
    assert peak > 5 * night


def test_rain_lowers_demand(client, hour):
    dry = client.post("/predict", json=hour).json()["predicted_rentals"]
    wet = client.post("/predict", json={**hour, "rainfall": 8.0, "humidity": 95}).json()["predicted_rentals"]
    assert wet < dry


def test_invalid_input_is_rejected_with_422(client, hour):
    assert client.post("/predict", json={**hour, "hour": 24}).status_code == 422
    assert client.post("/predict", json={**hour, "humidity": 140}).status_code == 422
    assert client.post("/predict", json={**hour, "unexpected": 1}).status_code == 422


def test_batch_matches_single_predictions(client, hour):
    hours = [hour, {**hour, "hour": 3}, {**hour, "is_functioning": False}]
    batch = client.post("/predict/batch", json={"hours": hours}).json()
    singles = [client.post("/predict", json=h).json()["predicted_rentals"] for h in hours]
    assert [f["predicted_rentals"] for f in batch["forecasts"]] == singles
    assert batch["total_rentals"] == sum(singles)


def test_metrics_expose_traffic_and_forecasts(client, hour):
    client.post("/predict", json=hour)
    client.post("/predict", json={**hour, "is_functioning": False})
    body = client.get("/metrics").text
    assert 'bike_api_requests_total{method="POST",path="/predict",status="200"}' in body
    assert 'bike_api_forecasts_total{service="open"}' in body
    assert 'bike_api_forecasts_total{service="closed"}' in body
    assert "bike_api_request_duration_seconds_bucket" in body
    assert 'bike_api_model_info{model="hgb_poisson"' in body


def test_unknown_paths_do_not_create_new_metric_labels(client):
    client.get("/no-such-page-123")
    assert "/no-such-page-123" not in client.get("/metrics").text
