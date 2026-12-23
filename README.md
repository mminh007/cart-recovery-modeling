# 🧠 Cart Abandonment AI — Repo 1: Modeling, Fine-tuning & MLOps Pipeline

> **Repository 1 of 3** in the **Cart Abandonment Recovery AI System**.  
> Owns the end-to-end training lifecycle: **Data Ingestion → Leakage-Free Feature Engineering → Tabular ML Training (Google Colab) → Vietnamese LLM Fine-tuning (vast.ai) → Model Registry & Export (MLflow / HuggingFace Hub)**.

---

## 📁 Repository Structure

```text
fine-tuning/
├── README.md                             # Project overview & quickstart guide
├── pyproject.toml                        # Dependencies, packaging & pytest/ruff config
├── Makefile                              # Common developer & MLOps commands
├── docker-compose.yml                    # Local MLOps stack (Postgres + MLflow + Airflow + Jupyter)
├── dvc.yaml                              # Reproducible DVC data pipeline stages
├── .env.example                          # Environment variables template (Local & Cloud S3/GCS)
│
├── docs/                                 # 📚 Public repository documentation
│   ├── README.md                         # Documentation index
│   └── architecture.md                   # Living system architecture, module map & quality gates
│
├── configs/                              # ⚙️ Model hyperparameters & shared feature contract
│   ├── feature_schema.yaml               # Shared feature schema contract between Repo 1 & Repo 2
│   ├── ml/                               # Hyperparameter configs for all 5 Tabular ML models
│   └── llm/                              # SFT (QLoRA), DPO & vLLM serving configurations
│
├── dags/                                 # 🔄 Apache Airflow orchestration DAGs (3 decoupled pipelines)
│   ├── cart_abandonment_data_dag.py      # DAG 1: Ingestion, validation, feature engineering & MLflow lineage
│   ├── cart_abandonment_training_dag.py  # DAG 2: 5-model Tabular ML training & blocking Quality Gates
│   └── cart_abandonment_llm_dag.py       # DAG 3: Independent Vietnamese LLM SFT + DPO alignment & safety gates
│
├── data/                                 # 💾 Datasets (tracked by DVC, ignored by Git)
│   ├── raw/                              # Immutable raw CSVs (REES46, Hillstrom, Criteo, Tiki)
│   ├── processed/                        # Validated datasets (.parquet for ML, .jsonl for LLM)
│   └── synthetic/                        # Synthetic SFT/DPO data generation scripts & outputs
│
├── notebooks/                            # 📓 Exploratory Data Analysis (EDA) & Colab training notebooks
│   ├── 01_rees46_eda.ipynb               # Deep-dive EDA on REES46 clickstream events
│   ├── 02_hillstrom_criteo_eda.ipynb     # Uplift RCT analysis (Hillstrom/Criteo) & Tiki catalog EDA
│   ├── 03_colab_training_pipeline.ipynb  # Colab training pipeline with checkpoint/resume
│   ├── 04_rees46_churn_insight_eda.ipynb # Churn insight & adaptive window EDA on REES46
│   ├── 05_rees46_multicat_insight_deepdive.ipynb        # Multi-category clickstream deep-dive (template)
│   └── 05_rees46_multicat_insight_deepdive-runned.ipynb # Executed multi-category deep-dive (42.45M rows)
│
├── src/                                  # 🧩 Core Python package
│   ├── data_prep/                        # Chunked I/O, validators & leakage-free feature processors
│   ├── ml_models/                        # Base trainer contract & 5 concrete Tabular ML trainers
│   ├── training/                         # Checkpoint-aware multi-model training orchestrator
│   ├── llm_finetune/                     # QLoRA SFT & DPO alignment modules
│   ├── evaluation/                       # Metrics & blocking Quality Gate evaluators
│   ├── serving/                          # vLLM inference wrappers
│   └── utils/                            # Storage abstraction, Pydantic schema validator & MLflow
│
├── scripts/                              # 🚀 CLI scripts (dataset download, preprocess, train, vast.ai)
├── docker/                               # 🐳 Dockerfiles for Airflow, Training & vLLM Serving
└── tests/                                # ✅ Automated unit & integration test suite
```

---

## ⚡ Quickstart

All commands below should be executed from the `fine-tuning/` directory:

### 1. Run End-to-End Smoke Pipeline with Synthetic Demo Data (No 14GB Download Required)

```bash
# Step 1: Generate schema-accurate synthetic raw CSVs into data/raw/
python scripts/download_datasets.py --synthetic-demo

# Step 2: Validate raw schemas, null rates, and domain constraints
python -m src.data_prep.quality_filter --data-root data/raw --report-path data/processed/quality_report.json

# Step 3: Run leakage-free feature engineering & schema contract validation
python -m src.data_prep.feature_engineering --raw-dir data/raw --output-dir data/processed/ml --llm-output-dir data/processed/llm --schema-path configs/feature_schema.yaml

# Step 4: Train all 5 independent Tabular ML models (+ log runs & artifacts to MLflow)
python scripts/train_all.py --data-dir data/processed/ml --output-dir models

# Step 5: Build grounded Vietnamese LLM SFT/DPO datasets & run smoke alignment + safety gates
python scripts/run_llm_finetune.py --stage all --mode smoke

# Step 6: Run automated test suite
python -m pytest tests/
```

### 2. Download Full Datasets from Kaggle

```bash
# Configure KAGGLE_USERNAME and KAGGLE_KEY in .env or ~/.kaggle/kaggle.json
python scripts/download_datasets.py --dataset all
```

### 3. Launch Local MLOps Stack (Airflow + MLflow + Postgres + Jupyter)

```bash
cp .env.example .env
docker compose up -d --build

# Trigger the 3 decoupled end-to-end DAGs inside Airflow:
docker compose exec airflow airflow dags trigger cart_abandon_data_pipeline
docker compose exec airflow airflow dags trigger cart_abandon_ml_training
docker compose exec airflow airflow dags trigger cart_abandon_llm_finetune
```

- **MLflow Tracking & Artifact Server UI (`--serve-artifacts`):** http://localhost:5000
- **Apache Airflow UI:** http://localhost:8081
- **Jupyter Lab:** http://localhost:8888 (Token: `cart-abandon`)

### 4. vast.ai Full-REES46 Production Stack & Local Sync

Run the native PostgreSQL + MLflow (`--serve-artifacts`) + Airflow (`LocalExecutor`) stack on a vast.ai GPU instance for full-scale REES46 (~110M rows) processing via DuckDB, live W&B dual-tracking, and gate-safe private HuggingFace Hub auto-publishing:

```bash
# On vast.ai (after uploading repo & .env; configure HF_TOKEN, WANDB_API_KEY, KAGGLE_USERNAME/KEY)
REPO_DIR=/workspace/fine-tuning bash scripts/vast_mlops_up.sh

# From Windows PowerShell: open private SSH tunnel to Airflow (:8081) & MLflow (:5000)
ssh -p <PORT> root@<IP> -L 8081:127.0.0.1:8081 -L 5000:127.0.0.1:5000

# Trigger cart_abandon_data_pipeline (rees46_engine=duckdb, auto_download_kaggle=true)
# -> auto-triggers cart_abandon_ml_training -> logs to MLflow/W&B & publishes gate-passing models to HF Hub

# Pull full Airflow & MLflow history back to Windows Docker Compose (auto-snapshots .backups/ first)
python scripts/vast_sync.py pull --host root@<IP> --port <PORT>

# On rental #2+, push prior local history up before starting the next versioned run
python scripts/vast_sync.py push --host root@<IP> --port <PORT>
```

---

## 📚 Documentation

- [System Architecture & Module Map](./docs/architecture.md)
- [Documentation Index](./docs/README.md)
