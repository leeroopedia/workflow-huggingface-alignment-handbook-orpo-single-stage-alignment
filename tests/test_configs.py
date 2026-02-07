"""Tests for ORPO configuration dataclasses."""

import sys
from pathlib import Path

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orpo_alignment.training.configs import ORPOConfig, ScriptArguments


def test_script_arguments_defaults():
    """ScriptArguments should have sensible defaults."""
    args = ScriptArguments(dataset_name="test/dataset")
    assert args.dataset_name == "test/dataset"
    assert args.dataset_train_split == "train"
    assert args.ignore_bias_buffers is False


def test_orpo_config_chat_template():
    """ORPOConfig should accept an optional chat_template."""
    config = ORPOConfig(output_dir="tmp", chat_template="{{ messages }}")
    assert config.chat_template == "{{ messages }}"


def test_orpo_config_defaults():
    """ORPOConfig without chat_template should default to None."""
    config = ORPOConfig(output_dir="tmp")
    assert config.chat_template is None
