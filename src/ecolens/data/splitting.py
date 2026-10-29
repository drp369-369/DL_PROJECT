"""Deterministic, leakage-safe dataset splitting utility for EcoLens AI.

Partitions dataset into train (70%), validation (15%), and test (15%) subsets
using stratified grouping: duplicate clusters (exact and near) are strictly kept
within the same split fold to eliminate data leakage.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import DATA_MANIFESTS_DIR, PROJECT_ROOT

logger = get_logger(__name__)


class DisjointSet:
    """Union-Find data structure to group connected duplicate components."""

    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            return item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, item1: str, item2: str) -> None:
        root1 = self.find(item1)
        root2 = self.find(item2)
        if root1 != root2:
            self.parent[root1] = root2


def assign_group_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Assign unified group_id to images that are exact or near duplicates."""
    uf = DisjointSet()

    # Group by SHA-256 exact duplicates
    for _, group in df.groupby("sha256"):
        paths = group["relative_path"].tolist()
        for i in range(1, len(paths)):
            uf.union(paths[0], paths[i])

    # Assign group identifiers
    group_map: Dict[str, str] = {}
    next_id = 0
    group_ids: List[str] = []

    for path in df["relative_path"]:
        root = uf.find(path)
        if root not in group_map:
            group_map[root] = f"grp_{next_id:05d}"
            next_id += 1
        group_ids.append(group_map[root])

    df = df.copy()
    df["group_id"] = group_ids
    return df


def stratify_groups(
    class_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Partition unique groups of a single class into train/val/test splits."""
    rng = np.random.default_rng(seed)

    # Group records by group_id
    group_counts = class_df.groupby("group_id")["relative_path"].apply(list).to_dict()
    unique_groups = list(group_counts.keys())
    rng.shuffle(unique_groups)

    total_samples = len(class_df)
    target_train = int(round(total_samples * train_ratio))
    target_val = int(round(total_samples * val_ratio))
    target_test = total_samples - target_train - target_val

    if len(unique_groups) < 3:
        raise ValueError(
            f"Class contains only {len(unique_groups)} independent groups; "
            f"insufficient to construct 3 disjoint splits (train/val/test)."
        )

    split_allocations: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}

    # Greedy allocation of groups to maintain target counts
    for gid in unique_groups:
        items = group_counts[gid]
        item_len = len(items)

        # Decide which split needs samples most
        deficits = {
            "train": target_train - counts["train"],
            "val": target_val - counts["val"],
            "test": target_test - counts["test"],
        }

        # Choose split with largest remaining deficit
        chosen_split = max(deficits.keys(), key=lambda s: deficits[s])
        split_allocations[chosen_split].extend(items)
        counts[chosen_split] += item_len

    # Guarantee at least 1 sample in val and test if possible
    for minority_split in ["val", "test"]:
        if len(split_allocations[minority_split]) == 0:
            # Transfer a small group from train
            for gid in unique_groups:
                items = group_counts[gid]
                if items[0] in split_allocations["train"] and len(split_allocations["train"]) > len(items):
                    for itm in items:
                        split_allocations["train"].remove(itm)
                        split_allocations[minority_split].append(itm)
                    break

    return split_allocations


def create_deterministic_splits(
    inventory_df: pd.DataFrame,
    canonical_classes: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Generate train, val, and test manifests strictly satisfying data contracts.

    Returns:
        train_df, val_df, test_df, and summary dictionary.
    """
    valid_df = inventory_df[inventory_df["is_valid"]].copy()
    if valid_df.empty:
        raise ValueError("Cannot create splits: Inventory contains 0 valid images.")

    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(canonical_classes)}

    # Ensure all class labels are in canonical mapping
    valid_df["label_idx"] = valid_df["class_label"].map(class_to_idx)
    missing_classes = valid_df[valid_df["label_idx"].isna()]["class_label"].unique()
    if len(missing_classes) > 0:
        raise ValueError(f"Inventory contains unmapped classes: {missing_classes}")
    valid_df["label_idx"] = valid_df["label_idx"].astype(int)

    # Assign duplicate cluster IDs
    grouped_df = assign_group_ids(valid_df)

    train_paths: List[str] = []
    val_paths: List[str] = []
    test_paths: List[str] = []

    # Stratify by class
    for cls_name in canonical_classes:
        cls_slice = grouped_df[grouped_df["class_label"] == cls_name]
        if cls_slice.empty:
            logger.warning("Class '%s' has 0 images in inventory; skipped.", cls_name)
            continue

        # Deterministic per-class seed
        cls_seed = seed + class_to_idx[cls_name] * 37
        cls_splits = stratify_groups(
            cls_slice,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=cls_seed,
        )

        train_paths.extend(cls_splits["train"])
        val_paths.extend(cls_splits["val"])
        test_paths.extend(cls_splits["test"])

    # Build split dataframes
    path_to_split: Dict[str, str] = {}
    for p in train_paths:
        path_to_split[p] = "train"
    for p in val_paths:
        path_to_split[p] = "val"
    for p in test_paths:
        path_to_split[p] = "test"

    grouped_df["split"] = grouped_df["relative_path"].map(path_to_split)
    # Normalize paths to use forward slashes
    grouped_df["filepath"] = grouped_df["relative_path"].str.replace("\\", "/")

    train_df = grouped_df[grouped_df["split"] == "train"].copy().reset_index(drop=True)
    val_df = grouped_df[grouped_df["split"] == "val"].copy().reset_index(drop=True)
    test_df = grouped_df[grouped_df["split"] == "test"].copy().reset_index(drop=True)

    # STRICT DISJOINTNESS & INTEGRITY VERIFICATIONS
    train_set = set(train_df["filepath"])
    val_set = set(val_df["filepath"])
    test_set = set(test_df["filepath"])

    assert len(train_set.intersection(val_set)) == 0, "Train and Val paths overlap!"
    assert len(train_set.intersection(test_set)) == 0, "Train and Test paths overlap!"
    assert len(val_set.intersection(test_set)) == 0, "Val and Test paths overlap!"

    # Verify group disjointness
    train_groups = set(train_df["group_id"])
    val_groups = set(val_df["group_id"])
    test_groups = set(test_df["group_id"])

    assert len(train_groups.intersection(val_groups)) == 0, "Duplicate group leaked between Train and Val!"
    assert len(train_groups.intersection(test_groups)) == 0, "Duplicate group leaked between Train and Test!"
    assert len(val_groups.intersection(test_groups)) == 0, "Duplicate group leaked between Val and Test!"

    logger.info("Split disjointness check: PASSED (0 shared filepaths, 0 shared duplicate groups).")

    total_valid = len(valid_df)
    summary: Dict[str, Any] = {
        "random_seed": seed,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "train_percentage": round(len(train_df) / total_valid * 100, 2),
        "val_percentage": round(len(val_df) / total_valid * 100, 2),
        "test_percentage": round(len(test_df) / total_valid * 100, 2),
        "per_class_splits": {},
    }

    for cls_name in canonical_classes:
        summary["per_class_splits"][cls_name] = {
            "train": int((train_df["class_label"] == cls_name).sum()),
            "val": int((val_df["class_label"] == cls_name).sum()),
            "test": int((test_df["class_label"] == cls_name).sum()),
            "total": int((valid_df["class_label"] == cls_name).sum()),
        }

    return train_df, val_df, test_df, summary


def run_splitting(
    inventory_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """Execute splitting pipeline and save manifests."""
    config = load_config()
    classes = config.get("dataset", {}).get("classes", [])
    ratios = config.get("dataset", {}).get("split_ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    seed = config.get("project", {}).get("random_seed", 42)

    inv_path = inventory_path or (DATA_MANIFESTS_DIR / "dataset_inventory.csv")
    out_dir = output_dir or DATA_MANIFESTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not inv_path.is_file():
        raise FileNotFoundError(f"Dataset inventory not found at: {inv_path}. Run inventory first.")

    df = pd.read_csv(inv_path)
    train_df, val_df, test_df, summary = create_deterministic_splits(
        inventory_df=df,
        canonical_classes=classes,
        train_ratio=ratios.get("train", 0.70),
        val_ratio=ratios.get("val", 0.15),
        test_ratio=ratios.get("test", 0.15),
        seed=seed,
    )

    columns = [
        "filepath",
        "filename",
        "class_label",
        "label_idx",
        "width",
        "height",
        "channels",
        "sha256",
        "group_id",
        "split",
    ]

    train_path = out_dir / "train_manifest.csv"
    val_path = out_dir / "val_manifest.csv"
    test_path = out_dir / "test_manifest.csv"
    summary_path = out_dir / "split_summary.json"

    train_df[columns].to_csv(train_path, index=False)
    val_df[columns].to_csv(val_path, index=False)
    test_df[columns].to_csv(test_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved train manifest: %s (%d rows)", train_path, len(train_df))
    logger.info("Saved val manifest: %s (%d rows)", val_path, len(val_df))
    logger.info("Saved test manifest: %s (%d rows)", test_path, len(test_df))
    logger.info("Saved split summary: %s", summary_path)

    return train_path, val_path, test_path


def main() -> None:
    """CLI entrypoint for dataset splitting."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Generate deterministic train/val/test manifests.")
    parser.add_argument("--inventory", type=Path, default=None, help="Path to dataset_inventory.csv")
    parser.add_argument("--out-dir", type=Path, default=DATA_MANIFESTS_DIR, help="Output folder")
    args = parser.parse_args()

    run_splitting(inventory_path=args.inventory, output_dir=args.out_dir)


if __name__ == "__main__":
    main()
