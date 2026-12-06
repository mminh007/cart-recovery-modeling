.PHONY: help setup download-demo download-kaggle process-data train-ml finetune-llm-smoke pipeline-e2e init-mlflow test docker-up docker-down clean

PYTHON ?= python

help:
	@echo "Cart Abandonment Modeling & Fine-tune — Commands"
	@echo "  make setup               Install core + dev dependencies"
	@echo "  make download-demo       Generate schema-accurate synthetic raw data for local testing"
	@echo "  make download-kaggle     Download full datasets from Kaggle (requires KAGGLE credentials)"
	@echo "  make process-data        Run data validation + REES46/Hillstrom/Catalog processors"
	@echo "  make train-ml            Train all 5 independent Tabular ML models + log to MLflow"
	@echo "  make finetune-llm-smoke  Build LLM SFT/DPO datasets + run smoke validation & gates"
	@echo "  make pipeline-e2e        Run demo data -> feature engineering -> ML train -> LLM smoke"
	@echo "  make init-mlflow         Initialize MLflow experiments"
	@echo "  make test                Run unit & integration test suite"
	@echo "  make docker-up           Start Airflow + MLflow + Postgres + Jupyter via Docker Compose"
	@echo "  make docker-down         Stop Docker Compose stack"

setup:
	$(PYTHON) -m pip install -e ".[dev]"

download-demo:
	$(PYTHON) scripts/download_datasets.py --synthetic-demo

download-kaggle:
	$(PYTHON) scripts/download_datasets.py --dataset all

process-data:
	$(PYTHON) -m src.data_prep.quality_filter --data-root data/raw --report-path data/processed/quality_report.json
	$(PYTHON) -m src.data_prep.feature_engineering --raw-dir data/raw --output-dir data/processed/ml --llm-output-dir data/processed/llm --schema-path configs/feature_schema.yaml

train-ml:
	$(PYTHON) scripts/train_all.py --data-dir data/processed/ml --output-dir models

finetune-llm-smoke:
	$(PYTHON) scripts/run_llm_finetune.py --stage all --mode smoke

pipeline-e2e: download-demo process-data train-ml finetune-llm-smoke

init-mlflow:
	$(PYTHON) -m src.utils.mlflow_config --init

test:
	$(PYTHON) -m pytest tests/

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
