"""Data acquisition, auditing, exploratory analysis, and splitting modules."""

from ecolens.data.acquisition import acquire_realwaste_dataset
from ecolens.data.inventory import DatasetAuditor, run_inventory
from ecolens.data.splitting import create_deterministic_splits, run_splitting
from ecolens.data.eda import run_eda

__all__ = [
    "acquire_realwaste_dataset",
    "DatasetAuditor",
    "run_inventory",
    "create_deterministic_splits",
    "run_splitting",
    "run_eda",
]
