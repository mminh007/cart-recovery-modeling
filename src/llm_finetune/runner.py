"""LLM SFT (QLoRA) and DPO alignment pipeline runner with MLflow tracking & safety gates.

Supports two execution modes:
- ``smoke``: CPU-friendly end-to-end validation (Airflow local Docker / CI) verifying dataset
  contracts, guardrail compliance, adapter manifests, and MLflow tracking.
- ``qlora``: Full GPU QLoRA fine-tuning via HuggingFace ``transformers`` + ``peft`` + ``trl``
  (executed on vast.ai / GPU nodes).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.llm_finetune.data_builder import evaluate_sft_guardrails
from src.utils.config_loader import load_yaml_config
from src.utils.mlflow_config import log_run_to_mlflow
from src.utils.wandb_tracker import WandbRunContext

LLM_QUALITY_GATES: dict[str, tuple[str, float]] = {
    "hallucination_rate": ("max", 0.0),
    "tone_compliance": ("min", 0.95),
    "char_limit_compliance": ("min", 0.95),
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL dataset not found: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_llm_quality_gates(
    metrics: dict[str, float],
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Check LLM safety & controllability metrics against blocking release gates."""
    failures: list[str] = []
    details: dict[str, Any] = {}

    for metric_key, (direction, threshold) in LLM_QUALITY_GATES.items():
        actual = float(metrics.get(metric_key, 1.0 if direction == "max" else 0.0))
        passed = (actual <= threshold) if direction == "max" else (actual >= threshold)
        details[metric_key] = {
            "actual": actual,
            "threshold": threshold,
            "direction": direction,
            "passed": passed,
        }
        if not passed:
            op = ">" if direction == "max" else "<"
            failures.append(f"{metric_key}={actual:.4f} {op} threshold {threshold:.4f}")

    summary = {
        "all_passed": len(failures) == 0,
        "failures": failures,
        "gates": details,
    }
    if failures and raise_on_failure:
        raise RuntimeError("LLM Quality Gate(s) failed: " + "; ".join(failures))
    return summary


def run_sft_stage(
    sft_config_path: str | Path = "configs/llm/sft_qwen2.5_7b.yaml",
    mode: str = "smoke",
    enable_mlflow: bool = True,
    llm_data_dir: str | Path | None = None,
    model_root: str | Path | None = None,
    raw_version: str | None = None,
    preprocess_version: str | None = None,
) -> dict[str, Any]:
    """Execute QLoRA SFT stage (or CPU smoke validation) and log run to MLflow."""
    cfg = load_yaml_config(sft_config_path)
    base_model = str(cfg["base_model"])
    train_path = (
        Path(llm_data_dir) / Path(cfg["train_file"]).name
        if llm_data_dir is not None
        else Path(cfg["train_file"])
    )
    eval_path = (
        Path(llm_data_dir) / Path(cfg["eval_file"]).name
        if llm_data_dir is not None
        else Path(cfg["eval_file"])
    )
    out_dir = (
        Path(model_root) / Path(cfg["output_dir"]).name
        if model_root is not None
        else Path(cfg["output_dir"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _read_jsonl(train_path)
    eval_rows = _read_jsonl(eval_path)
    if not train_rows or not eval_rows:
        raise ValueError("SFT train/eval JSONL files must be non-empty")

    lineage_meta = {
        k: v
        for k, v in {
            "raw_version": raw_version,
            "preprocess_version": preprocess_version,
        }.items()
        if v
    }
    run_name = f"sft-{Path(base_model).name}-{mode}"
    if preprocess_version:
        run_name = f"{run_name}-{preprocess_version}"
    wb_tags = ["llm_finetune", "sft", mode] + ([preprocess_version] if preprocess_version else [])
    run_params = {
        "base_model": base_model,
        "mode": mode,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        **cfg.get("qlora", {}),
        **lineage_meta,
    }
    wandb_run_id: str | None = None
    wandb_run_url: str | None = None

    with WandbRunContext(
        run_name=run_name,
        job_type="llm_sft",
        config=run_params,
        tags=wb_tags,
        group=preprocess_version,
        enabled=(mode != "smoke"),
    ) as wb:
        if mode == "qlora":
            try:
                import torch  # type: ignore[import-not-found]
                from datasets import Dataset  # type: ignore[import-not-found]
                from peft import LoraConfig  # type: ignore[import-not-found]
                from transformers import (  # type: ignore[import-not-found]
                    AutoModelForCausalLM,
                    AutoTokenizer,
                    BitsAndBytesConfig,
                    TrainingArguments,
                )
                from trl import SFTTrainer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "QLoRA mode requires GPU libraries: "
                    "pip install torch transformers datasets peft trl bitsandbytes accelerate"
                ) from exc

            if not torch.cuda.is_available():
                raise RuntimeError("QLoRA mode requires a CUDA GPU (use --mode smoke on CPU).")

            qlora_cfg = cfg.get("qlora", {})
            train_cfg = cfg.get("training", {})
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=bool(qlora_cfg.get("load_in_4bit", True)),
                bnb_4bit_quant_type=str(qlora_cfg.get("bnb_4bit_quant_type", "nf4")),
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            tokenizer = AutoTokenizer.from_pretrained(base_model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                base_model, quantization_config=bnb_config, device_map="auto"
            )
            peft_config = LoraConfig(
                r=int(qlora_cfg.get("r", 16)),
                lora_alpha=int(qlora_cfg.get("lora_alpha", 32)),
                lora_dropout=float(qlora_cfg.get("lora_dropout", 0.05)),
                task_type="CAUSAL_LM",
            )
            train_ds = Dataset.from_list(
                [{"text": tokenizer.apply_chat_template(r["messages"], tokenize=False)} for r in train_rows]
            )
            eval_ds = Dataset.from_list(
                [{"text": tokenizer.apply_chat_template(r["messages"], tokenize=False)} for r in eval_rows]
            )
            args = TrainingArguments(
                output_dir=str(out_dir),
                per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 4)),
                gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 4)),
                learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
                num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
                bf16=bool(train_cfg.get("bf16", True)),
                logging_steps=int(train_cfg.get("logging_steps", 20)),
                save_strategy="epoch",
                report_to="none",
            )
            trainer = SFTTrainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                peft_config=peft_config,
                dataset_text_field="text",
                max_seq_length=int(cfg.get("max_seq_length", 2048)),
                args=args,
            )
            trainer.train()
            trainer.save_model(str(out_dir))

        guardrail_metrics = evaluate_sft_guardrails(eval_rows)
        wb.log_metrics(guardrail_metrics)
        wandb_run_id = wb.run_id
        wandb_run_url = wb.run_url

    manifest = {
        "stage": "sft",
        "mode": mode,
        "base_model": base_model,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "qlora": cfg.get("qlora", {}),
        "metrics": guardrail_metrics,
        **lineage_meta,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "adapter_config_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    mlflow_info = None
    if enable_mlflow:
        mlflow_tags = {"pipeline": "llm_finetune", "stage": "sft", "mode": mode, **lineage_meta}
        if wandb_run_id:
            mlflow_tags["wandb_run_id"] = wandb_run_id
        if wandb_run_url:
            mlflow_tags["wandb_run_url"] = wandb_run_url
        mlflow_info = log_run_to_mlflow(
            experiment_key="llm_sft",
            run_name=run_name,
            params=run_params,
            metrics=guardrail_metrics,
            artifact_paths=[manifest_path, Path(sft_config_path)],
            tags=mlflow_tags,
        )

    return {
        "status": "completed",
        "mode": mode,
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "metrics": guardrail_metrics,
        "mlflow": mlflow_info,
    }


def run_dpo_stage(
    dpo_config_path: str | Path = "configs/llm/dpo_config.yaml",
    mode: str = "smoke",
    enable_mlflow: bool = True,
    metrics_output_path: str | Path | None = None,
    llm_data_dir: str | Path | None = None,
    model_root: str | Path | None = None,
    raw_version: str | None = None,
    preprocess_version: str | None = None,
) -> dict[str, Any]:
    """Execute DPO preference alignment stage (or CPU smoke validation) and log to MLflow."""
    cfg = load_yaml_config(dpo_config_path)
    sft_adapter_dir = (
        Path(model_root) / Path(cfg["sft_adapter_path"]).name
        if model_root is not None
        else Path(cfg["sft_adapter_path"])
    )
    dpo_path = (
        Path(llm_data_dir) / Path(cfg["dpo_file"]).name
        if llm_data_dir is not None
        else Path(cfg["dpo_file"])
    )
    out_dir = (
        Path(model_root) / Path(cfg["output_dir"]).name
        if model_root is not None
        else Path(cfg["output_dir"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not sft_adapter_dir.exists():
        raise FileNotFoundError(
            f"SFT adapter directory not found at {sft_adapter_dir}. Run SFT stage first."
        )

    dpo_rows = _read_jsonl(dpo_path)
    if not dpo_rows:
        raise ValueError(f"DPO dataset at {dpo_path} is empty")

    lineage_meta = {
        k: v
        for k, v in {
            "raw_version": raw_version,
            "preprocess_version": preprocess_version,
        }.items()
        if v
    }
    run_name = f"dpo-alignment-{mode}"
    if preprocess_version:
        run_name = f"{run_name}-{preprocess_version}"
    wb_tags = ["llm_finetune", "dpo", mode] + ([preprocess_version] if preprocess_version else [])
    run_params = {
        "sft_adapter_path": str(sft_adapter_dir),
        "mode": mode,
        "beta": cfg.get("beta", 0.1),
        "dpo_rows": len(dpo_rows),
        **lineage_meta,
    }
    wandb_run_id: str | None = None
    wandb_run_url: str | None = None

    with WandbRunContext(
        run_name=run_name,
        job_type="llm_dpo",
        config=run_params,
        tags=wb_tags,
        group=preprocess_version,
        enabled=(mode != "smoke"),
    ) as wb:
        if mode == "qlora":
            try:
                import torch  # type: ignore[import-not-found]
                from datasets import Dataset  # type: ignore[import-not-found]
                from transformers import (  # type: ignore[import-not-found]
                    AutoModelForCausalLM,
                    AutoTokenizer,
                    TrainingArguments,
                )
                from trl import DPOTrainer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "QLoRA DPO mode requires GPU libraries: "
                    "pip install torch transformers datasets peft trl bitsandbytes accelerate"
                ) from exc

            if not torch.cuda.is_available():
                raise RuntimeError("QLoRA DPO mode requires a CUDA GPU (use --mode smoke on CPU).")

            train_cfg = cfg.get("training", {})
            tokenizer = AutoTokenizer.from_pretrained(str(sft_adapter_dir))
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                str(sft_adapter_dir), torch_dtype=torch.bfloat16, device_map="auto"
            )
            ds = Dataset.from_list(
                [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in dpo_rows]
            )
            args = TrainingArguments(
                output_dir=str(out_dir),
                per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
                gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
                learning_rate=float(train_cfg.get("learning_rate", 5e-6)),
                num_train_epochs=float(train_cfg.get("num_train_epochs", 2)),
                bf16=bool(train_cfg.get("bf16", True)),
                report_to="none",
            )
            trainer = DPOTrainer(
                model=model,
                ref_model=None,
                args=args,
                beta=float(cfg.get("beta", 0.1)),
                train_dataset=ds,
                tokenizer=tokenizer,
                max_length=int(cfg.get("max_length", 2048)),
                max_prompt_length=int(cfg.get("max_prompt_length", 1024)),
            )
            trainer.train()
            trainer.save_model(str(out_dir))

        chosen_as_sft = [
            {"messages": [{"role": "assistant", "content": r["chosen"]}], "metadata": r["metadata"]}
            for r in dpo_rows
        ]
        rejected_as_sft = [
            {"messages": [{"role": "assistant", "content": r["rejected"]}], "metadata": r["metadata"]}
            for r in dpo_rows
        ]
        chosen_metrics = evaluate_sft_guardrails(chosen_as_sft)
        rejected_metrics = evaluate_sft_guardrails(rejected_as_sft)
        preference_margin = round(
            rejected_metrics["hallucination_rate"] - chosen_metrics["hallucination_rate"], 6
        )

        dpo_metrics = {
            **chosen_metrics,
            "rejected_hallucination_rate": rejected_metrics["hallucination_rate"],
            "preference_safety_margin": preference_margin,
        }
        wb.log_metrics(dpo_metrics)
        wandb_run_id = wb.run_id
        wandb_run_url = wb.run_url

    manifest = {
        "stage": "dpo",
        "mode": mode,
        "sft_adapter_path": str(sft_adapter_dir),
        "dpo_rows": len(dpo_rows),
        "beta": cfg.get("beta", 0.1),
        "metrics": dpo_metrics,
        **lineage_meta,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "dpo_adapter_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_out = Path(metrics_output_path) if metrics_output_path else (dpo_path.parent / "llm_eval_metrics.json")
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(dpo_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    mlflow_info = None
    if enable_mlflow:
        mlflow_tags = {"pipeline": "llm_finetune", "stage": "dpo", "mode": mode, **lineage_meta}
        if wandb_run_id:
            mlflow_tags["wandb_run_id"] = wandb_run_id
        if wandb_run_url:
            mlflow_tags["wandb_run_url"] = wandb_run_url
        mlflow_info = log_run_to_mlflow(
            experiment_key="llm_dpo",
            run_name=run_name,
            params=run_params,
            metrics=dpo_metrics,
            artifact_paths=[manifest_path, eval_out, Path(dpo_config_path)],
            tags=mlflow_tags,
        )

    return {
        "status": "completed",
        "mode": mode,
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "metrics_file": str(eval_out),
        "metrics": dpo_metrics,
        "mlflow": mlflow_info,
    }
