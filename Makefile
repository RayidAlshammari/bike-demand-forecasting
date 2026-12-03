PY ?= python

.PHONY: install train smoke test serve docker-build docker-run monitor-up monitor-down traffic deploy destroy

install:        ## training + serving + test dependencies
	$(PY) -m pip install -r requirements-train.txt

train:          ## full backtest of all candidates, export ONNX, write model card and figures
	$(PY) -m src.pipeline.train

smoke:          ## 2-week backtest of the selected model into /tmp, no figures
	$(PY) -m src.pipeline.train --only hgb_poisson --weeks 2 --output-dir /tmp/bike-smoke --no-figures

test:
	$(PY) -m pytest

serve:
	$(PY) -m uvicorn src.api.main:app --reload --port 8000

docker-build:
	docker build -t bike-demand-api .

docker-run:
	docker run --rm -p 8000:8000 bike-demand-api

monitor-up:     ## API + Prometheus (:9090) + Grafana (:3000, admin/admin) with the dashboard provisioned
	docker compose -f deploy/monitoring/docker-compose.yml up -d --build

monitor-down:
	docker compose -f deploy/monitoring/docker-compose.yml down

traffic:        ## replay real dataset hours against the local API for 5 minutes
	$(PY) scripts/generate_traffic.py --url http://localhost:8000 --minutes 5

deploy:         ## Google Cloud: PROJECT_ID=... [REGION=...] make deploy
	./infra/deploy.sh

destroy:        ## remove the Google Cloud deployment (keeps the artifact bucket unless FORCE=1)
	./infra/destroy.sh
