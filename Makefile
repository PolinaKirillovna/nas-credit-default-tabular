.PHONY: setup data lint type test smoke run-all flaml autopytorch report clean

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
	$(PYTHON) -m nas_credit.cli run-multiobjective
	$(PYTHON) -m nas_credit.cli build-ensemble --top-k 20
	$(PYTHON) -m nas_credit.cli tune-lightgbm --n-trials 100
	$(PYTHON) -m nas_credit.cli run-freeform --budget-s 300
	$(PYTHON) -m nas_credit.cli run-llm
	$(PYTHON) -m nas_credit.cli benchmark
	$(PYTHON) scripts/render_results.py
	@echo "Auto-PyTorch (make autopytorch, needs Docker) and FLAML (make flaml, nas-flaml env) run separately."

flaml:
	PYTHONPATH=src python -m nas_credit.flaml_ceiling --budget-s 300 --seeds 0,1,2

autopytorch:
	docker build --platform=linux/amd64 -t autopytorch-nas docker/autopytorch
	$(PYTHON) -m nas_credit.cli run-autopytorch --budget-s 1800 --seeds 0,1,2

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache
