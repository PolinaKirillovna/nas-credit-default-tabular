.PHONY: setup data lint type test smoke run-all report clean

PYTHON ?= python
PIP ?= pip

setup:
	$(PIP) install -e .
	$(PIP) install -r requirements.txt
	pre-commit install

data:
	$(PYTHON) -m nas_credit.cli download-data --config configs/experiment.yaml

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts
	$(PYTHON) scripts/check_no_leading_underscore.py

type:
	mypy src

test:
	pytest

smoke:
	$(PYTHON) -m nas_credit.cli download-data --config configs/smoke.yaml
	$(PYTHON) -m nas_credit.cli run-optuna --config configs/smoke.yaml
	$(PYTHON) -m nas_credit.cli run-llm --config configs/smoke.yaml
	$(PYTHON) -m nas_credit.cli benchmark --config configs/smoke.yaml

run-all:
	$(PYTHON) -m nas_credit.cli download-data
	$(PYTHON) -m nas_credit.cli run-optuna
	$(PYTHON) -m nas_credit.cli run-llm
	$(PYTHON) -m nas_credit.cli benchmark

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache
