"""Configuration loader for EcoLens AI.

Loads YAML configuration files and resolves relative paths against the project root.
"""

from pathlib import Path
from typing import Any, Dict, Optional

from ecolens.utils.paths import CONFIG_FILE, PROJECT_ROOT


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and parse the project YAML configuration.

    Args:
        config_path: Path to configuration YAML. Defaults to configs/config.yaml.

    Returns:
        Dictionary representation of configuration.

    Raises:
        FileNotFoundError: If the configuration file cannot be found.
        ImportError: If pyyaml is not yet installed in the current environment.
    """
    path = config_path or CONFIG_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found at: {path}")

    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load configuration files. "
            "Install it via `pip install pyyaml` or `pip install -r requirements.txt`."
        ) from exc

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration format in {path}; expected a mapping/dictionary.")

    return data
