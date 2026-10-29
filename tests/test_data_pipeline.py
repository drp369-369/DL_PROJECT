"""Automated test suite for Phase 1 data pipeline modules.

DISCLAIMER: All fixtures in this test file are tiny, synthetic in-memory images
created exclusively for unit testing pipeline logic (corruption handling,
duplicate grouping, and split disjointness). They are NEVER represented as
real RealWaste dataset evidence.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from ecolens.data.inventory import DatasetAuditor
from ecolens.data.splitting import create_deterministic_splits


class TestDataPipeline(unittest.TestCase):
    """Test inventory scanning, corruption detection, duplicate clustering, and split disjointness."""

    @classmethod
    def setUpClass(cls):
        """Create a temporary directory fixture with valid, duplicate, and corrupted images."""
        cls.temp_dir = tempfile.mkdtemp(prefix="ecolens_test_fixture_")
        cls.fixture_path = Path(cls.temp_dir)

        cls.classes = ["Cardboard", "Metal", "Plastic"]

        # Create class folders
        for c in cls.classes:
            (cls.fixture_path / c).mkdir(parents=True, exist_ok=True)

        # 1. Create valid images for Cardboard (6 images)
        for i in range(6):
            img = Image.new("RGB", (64, 64), color=(50 + i * 15, 10, 10))
            img.save(cls.fixture_path / "Cardboard" / f"cardboard_{i}.jpg")

        # 2. Create valid images for Metal (6 images) + 1 exact duplicate
        for i in range(6):
            img = Image.new("RGB", (64, 64), color=(10, 50 + i * 15, 10))
            img.save(cls.fixture_path / "Metal" / f"metal_{i}.jpg")
        # Duplicate metal_0 as metal_dup.jpg
        shutil.copyfile(
            cls.fixture_path / "Metal" / "metal_0.jpg",
            cls.fixture_path / "Metal" / "metal_dup.jpg",
        )

        # 3. Create valid images for Plastic (6 images) + 1 corrupted image
        for i in range(6):
            img = Image.new("RGB", (64, 64), color=(10, 10, 50 + i * 15))
            img.save(cls.fixture_path / "Plastic" / f"plastic_{i}.jpg")

        # Corrupted file: arbitrary non-image byte stream
        corrupt_file = cls.fixture_path / "Plastic" / "plastic_corrupt.jpg"
        with open(corrupt_file, "wb") as f:
            f.write(b"NOT_A_VALID_JPEG_HEADER_CORRUPTED_STREAM_TEST_DATA")

    @classmethod
    def tearDownClass(cls):
        """Remove temporary fixture files."""
        if cls.fixture_path.exists():
            shutil.rmtree(cls.fixture_path, ignore_errors=True)

    def test_inventory_auditing_and_corruption_detection(self):
        """Verify that auditor identifies valid dimensions and detects corrupted files."""
        auditor = DatasetAuditor(dataset_dir=self.fixture_path, expected_classes=self.classes)
        records = auditor.scan_dataset()

        # Expected: 6 cardboard + (6 metal + 1 dup) + (6 plastic + 1 corrupt) = 20 total
        self.assertEqual(len(records), 20)

        # Check valid vs corrupt
        valid_recs = [r for r in records if r.is_valid]
        corrupt_recs = [r for r in records if not r.is_valid]

        self.assertEqual(len(corrupt_recs), 1, "Exactly one corrupted image should be detected.")
        self.assertEqual(corrupt_recs[0].filename, "plastic_corrupt.jpg")
        self.assertIsNotNone(corrupt_recs[0].error)
        self.assertEqual(len(valid_recs), 19)

        # Check image dimensions on valid images
        for r in valid_recs:
            self.assertEqual(r.width, 64)
            self.assertEqual(r.height, 64)
            self.assertEqual(r.mode, "RGB")
            self.assertEqual(r.channels, 3)

    def test_exact_duplicate_detection(self):
        """Verify that exact byte duplicates share identical SHA-256 hashes."""
        auditor = DatasetAuditor(dataset_dir=self.fixture_path, expected_classes=self.classes)
        auditor.scan_dataset()
        exact_dups, _ = auditor.find_duplicate_clusters()

        self.assertEqual(len(exact_dups), 1, "Expected exactly 1 duplicate group.")
        dup_files = list(exact_dups.values())[0]
        self.assertEqual(len(dup_files), 2, "Duplicate group should contain 2 files.")
        file_names = [Path(p).name for p in dup_files]
        self.assertIn("metal_0.jpg", file_names)
        self.assertIn("metal_dup.jpg", file_names)

    def test_deterministic_stratified_splits(self):
        """Verify that splitting is deterministic given the same random seed."""
        auditor = DatasetAuditor(dataset_dir=self.fixture_path, expected_classes=self.classes)
        auditor.scan_dataset()
        report = auditor.generate_inventory_report(output_dir=self.fixture_path / "manifests")

        inv_df = pd.read_csv(self.fixture_path / "manifests" / "dataset_inventory.csv")

        # Run 1
        train1, val1, test1, _ = create_deterministic_splits(
            inventory_df=inv_df,
            canonical_classes=self.classes,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )

        # Run 2 with same seed
        train2, val2, test2, _ = create_deterministic_splits(
            inventory_df=inv_df,
            canonical_classes=self.classes,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )

        self.assertEqual(train1["filepath"].tolist(), train2["filepath"].tolist())
        self.assertEqual(val1["filepath"].tolist(), val2["filepath"].tolist())
        self.assertEqual(test1["filepath"].tolist(), test2["filepath"].tolist())

    def test_split_disjointness_and_duplicate_isolation(self):
        """Verify that split sets are completely disjoint and duplicates never cross folds."""
        auditor = DatasetAuditor(dataset_dir=self.fixture_path, expected_classes=self.classes)
        auditor.scan_dataset()
        auditor.generate_inventory_report(output_dir=self.fixture_path / "manifests")
        inv_df = pd.read_csv(self.fixture_path / "manifests" / "dataset_inventory.csv")

        train_df, val_df, test_df, summary = create_deterministic_splits(
            inventory_df=inv_df,
            canonical_classes=self.classes,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )

        train_set = set(train_df["filepath"])
        val_set = set(val_df["filepath"])
        test_set = set(test_df["filepath"])

        # 1. Path disjointness
        self.assertEqual(len(train_set.intersection(val_set)), 0, "Train and Val paths must not overlap.")
        self.assertEqual(len(train_set.intersection(test_set)), 0, "Train and Test paths must not overlap.")
        self.assertEqual(len(val_set.intersection(test_set)), 0, "Val and Test paths must not overlap.")

        # 2. Duplicate group isolation (metal_0.jpg and metal_dup.jpg must be in same split)
        metal_0_split = None
        metal_dup_split = None

        for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            fns = df["filename"].tolist()
            if "metal_0.jpg" in fns:
                metal_0_split = name
            if "metal_dup.jpg" in fns:
                metal_dup_split = name

        self.assertIsNotNone(metal_0_split)
        self.assertEqual(
            metal_0_split,
            metal_dup_split,
            f"Duplicate images leaked across different splits ({metal_0_split} vs {metal_dup_split})!",
        )

    def test_canonical_class_mapping(self):
        """Verify integer label mapping is consistent across all splits."""
        auditor = DatasetAuditor(dataset_dir=self.fixture_path, expected_classes=self.classes)
        auditor.scan_dataset()
        auditor.generate_inventory_report(output_dir=self.fixture_path / "manifests")
        inv_df = pd.read_csv(self.fixture_path / "manifests" / "dataset_inventory.csv")

        train_df, val_df, test_df, _ = create_deterministic_splits(
            inventory_df=inv_df,
            canonical_classes=self.classes,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )

        all_splits = pd.concat([train_df, val_df, test_df])
        for _, row in all_splits.iterrows():
            expected_idx = self.classes.index(row["class_label"])
            self.assertEqual(row["label_idx"], expected_idx)


if __name__ == "__main__":
    unittest.main()
