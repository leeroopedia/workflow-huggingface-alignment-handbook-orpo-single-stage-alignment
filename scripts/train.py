#!/usr/bin/env python3
"""ORPO single-stage alignment training script.

Usage:
    # Minimal run (single GPU, small model):
    python scripts/train.py --config config/default.yaml

    # With accelerate (multi-GPU / FSDP):
    accelerate launch --config_file config/accelerate/fsdp.yaml \\
        scripts/train.py --config config/experiments/zephyr_141b_orpo.yaml

    # CLI overrides (any YAML key can be overridden):
    python scripts/train.py --config config/default.yaml \\
        --learning_rate 1e-6 --num_train_epochs 3

    # Direct CLI (no config file):
    python scripts/train.py \\
        --dataset_name trl-lib/ultrafeedback_binarized \\
        --model_name_or_path Qwen/Qwen2-0.5B-Instruct \\
        --output_dir outputs/test-run \\
        --num_train_epochs 1 \\
        --per_device_train_batch_size 2 \\
        --gradient_checkpointing \\
        --no_remove_unused_columns
"""

import logging
import sys

from trl import ModelConfig, TrlParser

# Add src/ to path so the package is importable without pip install
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

from orpo_alignment.training.configs import ORPOConfig, ScriptArguments
from orpo_alignment.training.trainer import run_orpo_training

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = TrlParser((ScriptArguments, ORPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    logger.info("Starting ORPO single-stage alignment training...")
    run_orpo_training(script_args, training_args, model_args)
    logger.info("Done.")


if __name__ == "__main__":
    main()
