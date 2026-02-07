"""YAML configuration loading utility.

Provides a thin helper that merges a YAML config file with CLI overrides,
which is used by the training entry-point when ``--config`` is supplied.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Read a YAML config file and return its contents as a dict.

    Args:
        config_path: Path to a ``.yaml`` / ``.yml`` configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If *config_path* does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info("Loading config from %s", config_path)
    with open(config_path, "r") as fh:
        config = yaml.safe_load(fh)

    if config is None:
        return {}
    return config
