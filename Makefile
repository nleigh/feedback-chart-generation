VENV_PYTHON = $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python))
PYTHON ?= $(if $(VENV_PYTHON),$(VENV_PYTHON),python)
NPM ?= npm
TEST_WORKERS ?= 4

.PHONY: ci lint test test-fast test-parallel test-cov test-integration typecheck smoke gui-check run-gui gui-build doctor \
	docker-build docker-up docker-down docker-logs

ci: lint typecheck test smoke gui-check

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest -n $(TEST_WORKERS) --no-cov

test-fast:
	$(PYTHON) -m pytest -n $(TEST_WORKERS) --no-cov -q

test-parallel:
	$(PYTHON) -m pytest -n $(TEST_WORKERS)

test-cov:
	$(PYTHON) -m pytest -n $(TEST_WORKERS) --cov=src --cov-report=term-missing:skip-covered

test-integration:
	$(PYTHON) -m pytest -m integration -n 0 --no-cov

smoke:
	$(PYTHON) scripts/ci_check.py --full

gui-check:
	cd gui && $(NPM) run lint && $(NPM) run test && $(NPM) run build

run-gui:
	$(PYTHON) -m src.cli studio --host 127.0.0.1 --port 8000

gui-build:
	cd gui && $(NPM) ci && $(NPM) run build

doctor:
	$(PYTHON) scripts/doctor.py

docker-build:
	docker compose build api worker

docker-up:
	docker compose up -d redis api worker

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f api worker
