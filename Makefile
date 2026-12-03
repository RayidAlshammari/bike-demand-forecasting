PY ?= python

.PHONY: install train smoke test serve docker-build docker-run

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
