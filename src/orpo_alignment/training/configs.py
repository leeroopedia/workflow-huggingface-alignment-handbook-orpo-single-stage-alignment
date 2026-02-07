"""Configuration dataclasses for ORPO training.

Extends TRL's built-in config classes with additional fields needed by
this workflow (e.g. ``chat_template``).
"""

from dataclasses import dataclass, field
from typing import Optional

import trl


@dataclass
class ScriptArguments(trl.ScriptArguments):
    """Script-level arguments for dataset and miscellaneous settings.

    Attributes:
        dataset_num_proc: Number of processes for dataset loading/processing.
        ignore_bias_buffers: Work around a torch distributed bug by ignoring
            boolean bias buffers during DDP synchronisation.
    """

    dataset_num_proc: Optional[int] = field(
        default=None,
        metadata={"help": "Number of workers for dataset loading."},
    )
    ignore_bias_buffers: bool = field(
        default=False,
        metadata={
            "help": "Fix for DDP bug when model has bias buffers with dtype=torch.bool."
        },
    )


@dataclass
class ORPOConfig(trl.ORPOConfig):
    """Extended ORPO training arguments.

    Adds ``chat_template`` on top of TRL's ``ORPOConfig`` so that users
    can specify a custom Jinja2 chat template in the YAML config.
    """

    chat_template: Optional[str] = field(
        default=None,
        metadata={"help": "Custom Jinja2 chat template applied to the tokenizer."},
    )
