"""ORPO training loop.

Orchestrates model/tokenizer loading, dataset preparation, ORPOTrainer
initialisation, training, evaluation, and model saving/publishing.
"""

import logging
import os

import datasets as hf_datasets
import torch
import transformers
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import ModelConfig, ORPOTrainer, get_peft_config

from ..data.dataset import get_dataset
from ..models.model_loader import get_model, get_tokenizer
from .configs import ORPOConfig, ScriptArguments

logger = logging.getLogger(__name__)


def run_orpo_training(
    script_args: ScriptArguments,
    training_args: ORPOConfig,
    model_args: ModelConfig,
) -> None:
    """Run the full ORPO training pipeline.

    Steps:
        1. Seed & logging setup
        2. Checkpoint detection
        3. Model & tokenizer loading (no reference model needed)
        4. Preference dataset loading
        5. ORPOTrainer initialisation & training
        6. Evaluation (optional)
        7. Model saving & optional Hub push

    Args:
        script_args: Dataset and script-level arguments.
        training_args: ORPO training hyperparameters.
        model_args: Model architecture and loading arguments.
    """
    # ── 1. Seed & logging ────────────────────────────────────────────
    set_seed(training_args.seed)

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    hf_datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    logger.info("Model parameters: %s", model_args)
    logger.info("Script parameters: %s", script_args)
    logger.info("Training parameters: %s", training_args)

    # ── 2. Checkpoint detection ──────────────────────────────────────
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info("Checkpoint detected, resuming training at %s.", last_checkpoint)

    # ── 3. Model & tokenizer (no reference model for ORPO) ──────────
    model = get_model(model_args, training_args)
    tokenizer = get_tokenizer(model_args, training_args)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if script_args.ignore_bias_buffers:
        model._ddp_params_and_buffers_to_ignore = [
            name
            for name, buffer in model.named_buffers()
            if buffer.dtype == torch.bool
        ]

    # ── 4. Dataset ───────────────────────────────────────────────────
    dataset = get_dataset(script_args)
    for split in dataset:
        if "messages" in dataset[split].column_names:
            dataset[split] = dataset[split].remove_columns("messages")

    # ── 5. Training ──────────────────────────────────────────────────
    trainer = ORPOTrainer(
        model,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=(
            dataset[script_args.dataset_test_split]
            if training_args.eval_strategy != "no"
            else None
        ),
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
    )

    logger.info("*** Starting ORPO training ***")
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset[script_args.dataset_train_split])
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # ── 6. Evaluation ────────────────────────────────────────────────
    if training_args.eval_strategy != "no":
        logger.info("*** Running evaluation ***")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)

    # ── 7. Save & push ───────────────────────────────────────────────
    logger.info("Saving model to %s", training_args.output_dir)
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        logger.info("Pushing model to HuggingFace Hub")
        trainer.push_to_hub(dataset_name=script_args.dataset_name)

    logger.info("ORPO training completed successfully!")
