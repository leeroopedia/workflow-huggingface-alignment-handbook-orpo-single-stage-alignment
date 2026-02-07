"""Model and tokenizer loading for ORPO training.

Handles quantization config, device mapping, and attention implementation
selection.  ORPO does **not** require a reference model, so only a single
model is loaded — saving approximately 50 % GPU memory compared to DPO.
"""

import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer
from trl import ModelConfig, get_kbit_device_map, get_quantization_config

logger = logging.getLogger(__name__)


def get_tokenizer(
    model_args: ModelConfig,
    training_args,
) -> PreTrainedTokenizer:
    """Load and configure the tokenizer.

    Args:
        model_args: Model configuration containing ``model_name_or_path``,
            ``model_revision``, and ``trust_remote_code``.
        training_args: Training configuration; if it has a ``chat_template``
            attribute that is not ``None``, it will be applied to the tokenizer.

    Returns:
        A configured ``PreTrainedTokenizer``.
    """
    logger.info("Loading tokenizer from: %s", model_args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )

    chat_template = getattr(training_args, "chat_template", None)
    if chat_template is not None:
        logger.info("Applying custom chat template")
        tokenizer.chat_template = chat_template

    return tokenizer


def get_model(
    model_args: ModelConfig,
    training_args,
) -> AutoModelForCausalLM:
    """Load the causal language model for ORPO training.

    Supports optional quantization (e.g. 4-bit via bitsandbytes) and
    Flash Attention 2.

    Args:
        model_args: Model configuration including ``model_name_or_path``,
            ``torch_dtype``, ``attn_implementation``, and quantization flags.
        training_args: Training configuration; ``gradient_checkpointing``
            controls whether ``use_cache`` is disabled.

    Returns:
        An ``AutoModelForCausalLM`` instance ready for training.
    """
    logger.info("Loading model from: %s", model_args.model_name_or_path)

    torch_dtype = (
        model_args.torch_dtype
        if model_args.torch_dtype in ["auto", None]
        else getattr(torch, model_args.torch_dtype)
    )

    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        logger.info("Using quantization config: %s", type(quantization_config).__name__)

    gradient_checkpointing = getattr(training_args, "gradient_checkpointing", False)

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=not gradient_checkpointing,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        **model_kwargs,
    )

    logger.info(
        "Model loaded — dtype=%s, params=%.1fM",
        torch_dtype,
        sum(p.numel() for p in model.parameters()) / 1e6,
    )
    return model
