# Architecture — Cart Abandonment Modeling & Fine-Tuning (`fine-tuning`)

> **Living Architecture Document** for Repository 1 of 3 in the **Cart Abandonment Recovery AI System**.  
> Owns the end-to-end **Training & Artifact Generation** boundary (`Training ↔ Serving`), delivering versioned Tabular ML models, a shared Pydantic feature contract, and fine-tuned Vietnamese LLM adapters/weights to downstream repositories (`graph` and `deployment`).

---

## 1. System Context & Cross-Repo Boundaries

```mermaid
flowchart LR
    R1["Repo 1: fine-tuning\nData Prep · Tabular ML · LLM Fine-tune"]
    R2["Repo 2: graph\nMulti-Agent Inference & Orchestration"]
    R3["Repo 3: deployment\nServing Infra · vLLM · Monitoring"]

    R1 -->|"ML artifacts (MLflow / ONNX)\n+ configs/feature_schema.yaml"| R2
    R1 -->|"LLM weights (HuggingFace Hub)\n+ docker/Dockerfile.serve"| R3
    R2 -->|"Conversion outcomes\n(DPO preference & retrain data)"| R1
    R3 -->|"Drift alerts (Evidently)\nretrain triggers"| R1
```

| Contract | Producer → Consumer | Artifact / Interface |
|---|---|---|
| Feature Contract | Repo 1 → Repo 2 | `configs/feature_schema.yaml` + `src/utils/feature_schema.py` |
| Tabular ML Models | Repo 1 → Repo 2 | 5 trained models registered via MLflow / exported artifacts |
| Fine-tuned LLM | Repo 1 → Repo 3 | Merged QLoRA SFT/DPO weights + `configs/llm/vllm_serving.yaml` |
| Retrain Feedback | Repo 2 & 3 → Repo 1 | Real conversion outcomes & drift metrics |

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph DATA["1. Raw & Synthetic Sources (DVC-tracked)"]
        D1["REES46 Clickstream\n~109M events"]
        D2["Hillstrom / Criteo\nUplift RCT Data"]
        D3["Tiki/Shopee Catalog\n+ Synthetic SFT/DPO"]
    end

    subgraph PREP["2. Data Preparation (src/data_prep)"]
        P1["quality_filter.py\nSchema & domain checks"]
        P2["chunked_io.py + rees46_processor.py\nChunked & partitioned processing"]
        P3["hillstrom_processor.py +\ncatalog_loader.py"]
        P4["feature_engineering.py\nLeakage-free Parquet + Schema Gate"]
    end

    subgraph TRAIN["3. Training & Orchestration (src/ml_models, src/training, src/llm_finetune)"]
        M1["IntentClassifierTrainer (LightGBM)"]
        M2["ChurnPredictorTrainer (XGBoost)"]
        M3["UpliftModelTrainer (CausalML)"]
        M4["TimingOptimizerTrainer (Survival)"]
        M5["ChannelSelectorTrainer (Multiclass)"]
        ORCH["pipeline_runner.py +\ncheckpoint_manager.py"]
        LLM["LLM Fine-tuning\nQLoRA SFT → DPO Alignment"]
    end

    subgraph EVAL["4. Evaluation & Registry (src/evaluation, src/llm_finetune, src/utils)"]
        G1["ml_metrics.py + runner.py\nML & LLM Blocking Quality Gates"]
        REG["mlflow_config.py (--serve-artifacts) / HF Hub\nVersioned Model & Adapter Artifacts"]
    end

    D1 & D2 & D3 --> P1 --> P2 & P3 --> P4
    P4 --> ORCH --> M1 & M2 & M3 & M4 & M5
    P4 --> LLM
    M1 & M2 & M3 & M4 & M5 & LLM --> G1 --> REG
```

---

## 3. Codebase Module Map

```text
fine-tuning/
├── configs/
│   ├── feature_schema.yaml          # Shared cross-repo feature schema contract (v1.1.0, 21 intent / 19 churn EDA features)
│   ├── ml/                          # Hyperparameters & targets: intent, churn, uplift, timing, channel
│   └── llm/                         # SFT (Qwen2.5-7B / Vistral-7B), DPO, and vLLM serving configs
├── src/
│   ├── data_prep/
│   │   ├── chunked_io.py            # ChunkedCSVReader, PartitionWriter, CheckpointManager & PipelineStatus
│   │   ├── quality_filter.py        # Raw dataset schema, null-rate, and domain range validation
│   │   ├── rees46_processor.py      # Leakage-free session/cart labeling (7d right-censoring, adaptive churn cutoff, vectorized spooling)
│   │   ├── hillstrom_processor.py   # Treatment/control formatting for uplift & channel selection
│   │   ├── catalog_loader.py        # Vietnamese product catalog grounding loader
│   │   └── feature_engineering.py   # End-to-end feature generation (--chunked optional) & schema gate
│   ├── ml_models/
│   │   ├── base.py                  # BaseTabularTrainer contract + configs/ml/*.yaml hyperparameter loader
│   │   ├── intent_classifier.py     # IntentClassifierTrainer (calibrated LightGBM + Brier + sliced electronics AUC)
│   │   ├── churn_predictor.py       # ChurnPredictorTrainer (calibrated XGBoost + Brier score)
│   │   ├── uplift_model.py          # UpliftModelTrainer (CausalML X-Learner)
│   │   ├── timing_optimizer.py      # TimingOptimizerTrainer (Survival / CoxPH with log1p + cyclic sin/cos)
│   │   └── channel_selector.py      # ChannelSelectorTrainer (Multiclass LightGBM)
│   ├── training/
│   │   ├── pipeline_runner.py       # Multi-model orchestrator with checkpoint/resume, MLflow logging & metrics export
│   │   └── checkpoint_manager.py    # Checkpoint persistence utilities (local / Google Drive)
│   ├── evaluation/
│   │   └── ml_metrics.py            # ROC-AUC and blocking/recommended Quality Gates
│   ├── llm_finetune/
│   │   ├── data_builder.py          # Grounded Vietnamese ChatML SFT & DPO dataset builder + guardrail evaluator
│   │   └── runner.py                # Decoupled SFT (QLoRA) & DPO runner (`smoke` CPU / `qlora` GPU) + LLM safety gates
│   ├── serving/                     # vLLM serving wrapper (planned Sprint 5)
│   └── utils/
│       ├── config_loader.py         # YAML config loader
│       ├── data_versioning.py       # Versioned raw/preprocess resolution (Abadon_data_*_vN), lineage_manifest.json & Airflow toggle helpers
│       ├── feature_schema.py        # Pydantic schema contract validator
│       ├── mlflow_config.py         # Unified MLflow experiment setup & `log_run_to_mlflow` (with offline JSON fallback)
│       ├── prompt_templates.py      # Strategy-specific Vietnamese prompt templates
│       └── storage.py               # Storage abstraction (local / GDrive / S3 / GCS) & JSON checkpoints
├── dags/
│   ├── cart_abandonment_data_dag.py      # DAG 1: Versioned ingestion/features, MLflow lineage & UI-toggleable training trigger
│   ├── cart_abandonment_training_dag.py  # DAG 2: Version-selectable Tabular ML 5-model training & blocking Quality Gates
│   └── cart_abandonment_llm_dag.py       # DAG 3: Version-aware Vietnamese LLM SFT + DPO alignment & safety gates
├── scripts/
│   ├── download_datasets.py         # Kaggle & signal-rich synthetic demo dataset ingestion CLI
│   ├── preprocess_rees46.py         # Chunked REES46 preprocessing CLI
│   ├── train_tabular.py             # Single tabular model training CLI
│   ├── train_all.py                 # All-model training orchestrator CLI
│   ├── run_llm_finetune.py          # Independent LLM SFT + DPO fine-tuning & guardrail gate CLI
│   └── vast_entrypoint.sh           # GPU rental container startup entrypoint
├── docker/
│   ├── Dockerfile.airflow           # Local Airflow orchestration image
│   ├── Dockerfile.train             # ML & LLM training container
│   └── Dockerfile.serve             # vLLM inference container
├── notebooks/                       # EDA & Colab-ready training notebooks
└── tests/                           # Automated unit & contract test suite (pytest)
```

---

## 4. Quality Gates & Validation Contracts

Defined in `src/evaluation/ml_metrics.py` (`QUALITY_GATES`) and enforced before registering or promoting models:

| Model | Primary Metric | Minimum Threshold | Gate Level |
|---|---|---|---|
| `intent_classifier` | `auc_roc` | `>= 0.80` | **Blocking** |
| `churn_predictor` | `auc_roc` | `>= 0.70` | **Blocking** |
| `uplift_model` | `auuc` | `>= 0.03` | **Blocking** |
| `timing_optimizer` | `c_index` | `>= 0.65` | Recommended |
| `channel_selector` | `accuracy` | `>= 0.70` | Recommended |

LLM Safety & Controllability Gates (`LLM_QUALITY_GATES` in `src/llm_finetune/runner.py`):
- **Product / Price / Unauthorized Perk Hallucination Rate:** `0%` (Blocking)
- **Tone Compliance (No Spam/Pressure Words):** `>= 95%` (Blocking)
- **Channel Character-Limit Compliance (`push`/`sms`/`zalo`/`email`):** `>= 95%` (Blocking)
- **Planned Sprint 4–5 Benchmark Gates:** BERTScore `>= 0.85`, vLLM p95 Latency `<= 500ms` at `>= 50 req/s`

---

## 5. Compute & Storage Topology

- **Local Development & Versioned Data Layout:** Docker Compose stack (`docker-compose.yml`) providing Postgres, MLflow Tracking/Registry (`:5000`), Airflow (`:8081`), and Jupyter Lab (`:8888`). Airflow DAGs store immutable raw snapshots under `data/raw/Abadon_data_raw_vN/`, matching preprocessed tables + `lineage_manifest.json` under `data/processed/Abadon_data_preprocess_vN/`, and isolated model checkpoints/artifacts under `models/Abadon_data_preprocess_vN/`.
- **Airflow Cross-DAG Control & MLflow Lineage:** `cart_abandon_data_pipeline` supports `raw_version` / `preprocess_suffix` UI `Param`s, updates Airflow Variables (`AUTO_TRIGGER_TRAINING`, `AVAILABLE_PREPROCESS_VERSIONS`), and gates automatic triggering of `cart_abandon_ml_training` via `ShortCircuitOperator >> TriggerDagRunOperator`. Training runs tag `raw_version`, `preprocess_version`, and `data_lineage_run_id` in MLflow.
- **Tabular ML Training:** Colab-first notebook & CLI pipeline with chunked REES46 partitioning and checkpoint/resume (`src/training/pipeline_runner.py`).
- **LLM Fine-tuning & Serving:** GPU rental instances (vast.ai) via `scripts/vast_entrypoint.sh`, `docker/Dockerfile.train`, and `docker/Dockerfile.serve`.
- **Cloud Scale-Up Path:** Storage layer (`src/utils/storage.py`) and MLflow tracking URI abstract local paths vs `s3://` / `gs://` buckets for zero-code-change migration to Cloud Composer / Managed MLflow / Vertex AI or SageMaker.
