"""Replay real hours from the dataset against a running API, to fill the dashboard.

    python scripts/generate_traffic.py --url http://localhost:8000 --minutes 5
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features import WEATHER_COLUMNS  # noqa: E402
from src.pipeline.data_ingestion import load_raw  # noqa: E402


def to_request(row) -> dict:
    payload = {c: float(row[c]) for c in WEATHER_COLUMNS}
    payload.update(
        date=row["date"].date().isoformat(),
        hour=int(row["hour"]),
        is_holiday=bool(row["is_holiday"]),
        is_functioning=bool(row["is_functioning"]),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--rps", type=float, default=5, help="requests per second")
    args = parser.parse_args()

    rows = load_raw()
    end = time.time() + args.minutes * 60
    sent = 0
    with httpx.Client(base_url=args.url, timeout=5) as client:
        while time.time() < end:
            if random.random() < 0.1:
                batch = [to_request(r) for _, r in rows.sample(24).iterrows()]
                client.post("/predict/batch", json={"hours": batch})
            else:
                client.post("/predict", json=to_request(rows.sample(1).iloc[0]))
            if random.random() < 0.02:
                client.post("/predict", json={"hour": 30})  # a malformed request, shows up as 422
            sent += 1
            time.sleep(1 / args.rps)
    print(f"sent {sent} requests to {args.url}")


if __name__ == "__main__":
    main()
