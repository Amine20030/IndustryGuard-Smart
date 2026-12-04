PYTHON ?= python

.PHONY: ml-export test-ml test-ai test-e2e up down logs all

ml-export:
	$(PYTHON) ml/export_model.py

test-ml:
	$(PYTHON) -m unittest discover -s ml/tests -v

test-ai:
	$(PYTHON) -m unittest discover -s services/ai-inference-service/tests -v

test-e2e:
	$(PYTHON) -m unittest discover -s tests -v

up:
	docker compose up --build -d

down:
	docker compose down -v

logs:
	docker compose logs -f

all: ml-export test-ml test-ai test-e2e

