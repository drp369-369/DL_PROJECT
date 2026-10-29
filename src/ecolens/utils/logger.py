"""Centralized logging configuration for EcoLens AI.

Provides structured, reproducible console and file logging across all modules.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

DEFAULT_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
) -> None:
    """Configure root and package-level loggers.

    Args:
        level: Logging level (e.g. logging.INFO, logging.DEBUG).
        log_file: Optional file path to output logs.
        log_format: Log message string format.
        date_format: Date/time format string.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_file), encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=log_format,
        datefmt=date_format,
        handlers=handlers,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Get a named logger within the ecolens hierarchy.

    Args:
        name: Name of the logger, typically __name__.

    Returns:
        Configured logger instance.
    """
    return logging.getLogger(name)
