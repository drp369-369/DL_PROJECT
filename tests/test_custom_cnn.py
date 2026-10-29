"""Automated tests for Phase 2: Custom CNN Baseline and Data Pipeline.

DISCLAIMER: All fixtures used in this test module are synthetic, in-memory images
created exclusively for unit testing tensor shapes, normalization, and smoke training.
They are NEVER represented as real dataset evidence.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

from ecolens.models.custom_cnn import build_custom_cnn
from ecolens.training.dataset import create_dataset_from_manifest, load_and_preprocess_image
from ecolens.training.trainer import ModelTrainer, set_reproducibility_seeds


class TestCustomCNNPipeline(unittest.TestCase):
    """Test model shapes, normalization, augmentation isolation, and smoke training."""

    @classmethod
    def setUpClass(cls):
        """Create temporary synthetic dataset fixture."""
        cls.temp_dir = tempfile.mkdtemp(prefix="ecolens_cnn_fixture_")
        cls.fixture_path = Path(cls.temp_dir)
        cls.manifests_dir = cls.fixture_path / "manifests"
        cls.manifests_dir.mkdir(parents=True, exist_ok=True)

        cls.classes = [
            "Cardboard", "Food Organics", "Glass", "Metal",
            "Miscellaneous Trash", "Paper", "Plastic", "Textile Trash", "Vegetation"
        ]

        records = []
        # Create 2 synthetic images per class (18 images total)
        for idx, cls_name in enumerate(cls.classes):
            cls_dir = cls.fixture_path / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for img_i in range(2):
                img_path = cls_dir / f"sample_{img_i}.jpg"
                img = Image.new("RGB", (64, 64), color=((idx * 25) % 255, (img_i * 80) % 255, 120))
                img.save(img_path)
                records.append({
                    "filepath": str(img_path.resolve()),
                    "filename": img_path.name,
                    "class_label": cls_name,
                    "label_idx": idx,
                    "width": 64,
                    "height": 64,
                    "channels": 3,
                    "sha256": f"dummy_hash_{idx}_{img_i}",
                    "group_id": f"grp_{idx:02d}_{img_i}",
                    "split": "train" if img_i == 0 else "val",
                })

        df = pd.DataFrame(records)
        cls.train_manifest = cls.manifests_dir / "train_manifest.csv"
        cls.val_manifest = cls.manifests_dir / "val_manifest.csv"

        df[df["split"] == "train"].to_csv(cls.train_manifest, index=False)
        df[df["split"] == "val"].to_csv(cls.val_manifest, index=False)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary directory."""
        if cls.fixture_path.exists():
            shutil.rmtree(cls.fixture_path, ignore_errors=True)

    def test_model_architecture_and_output_shape(self):
        """Verify model output tensor shape is (B, 9) and probabilities sum to 1."""
        model = build_custom_cnn(input_shape=(224, 224, 3), num_classes=9)
        dummy_input = tf.random.uniform((2, 224, 224, 3), minval=0.0, maxval=1.0)
        outputs = model(dummy_input, training=False)

        self.assertEqual(outputs.shape, (2, 9), "Output shape must be (batch_size, 9)")
        # Softmax probabilities should sum to approximately 1.0 per row
        row_sums = tf.reduce_sum(outputs, axis=-1).numpy()
        np.testing.assert_allclose(row_sums, [1.0, 1.0], atol=1e-5)

        # Check required architectural landmarks
        layer_names = [l.name for l in model.layers]
        self.assertIn("conv2d_last", layer_names, "conv2d_last must exist for Grad-CAM hooking.")
        self.assertIn("global_average_pool", layer_names, "GlobalAveragePooling2D head required.")

    def test_dataset_batch_shapes_and_normalization(self):
        """Verify dataset yields (B, 224, 224, 3) images normalized to [0, 1]."""
        batch_size = 4
        ds = create_dataset_from_manifest(
            manifest_path=self.val_manifest,
            target_size=(224, 224),
            batch_size=batch_size,
            is_training=False,
            base_dir=self.fixture_path,
        )

        for images, labels in ds.take(1):
            self.assertEqual(images.shape, (batch_size, 224, 224, 3))
            self.assertEqual(labels.shape, (batch_size,))
            min_val = float(tf.reduce_min(images))
            max_val = float(tf.reduce_max(images))
            self.assertGreaterEqual(min_val, 0.0)
            self.assertLessEqual(max_val, 1.0)

    def test_validation_data_is_deterministic(self):
        """Verify that validation pipeline produces bit-exact identical tensors across passes."""
        ds1 = create_dataset_from_manifest(
            manifest_path=self.val_manifest,
            target_size=(224, 224),
            batch_size=4,
            is_training=False,
            base_dir=self.fixture_path,
        )
        ds2 = create_dataset_from_manifest(
            manifest_path=self.val_manifest,
            target_size=(224, 224),
            batch_size=4,
            is_training=False,
            base_dir=self.fixture_path,
        )

        batch1 = next(iter(ds1))[0].numpy()
        batch2 = next(iter(ds2))[0].numpy()

        np.testing.assert_array_equal(batch1, batch2, "Validation pipeline must be strictly deterministic.")

    def test_checkpoint_saving_and_reloading(self):
        """Verify that a saved model checkpoint can be reloaded and produces identical predictions."""
        model = build_custom_cnn(input_shape=(64, 64, 3), num_classes=9)
        dummy_x = tf.random.uniform((2, 64, 64, 3))
        pred_before = model(dummy_x, training=False).numpy()

        checkpoint_path = self.fixture_path / "test_model.keras"
        model.save(checkpoint_path)

        reloaded_model = tf.keras.models.load_model(checkpoint_path)
        pred_after = reloaded_model(dummy_x, training=False).numpy()

        np.testing.assert_allclose(pred_before, pred_after, atol=1e-5)

    def test_smoke_training_run(self):
        """Execute a 1-epoch smoke test training loop on synthetic test fixtures."""
        set_reproducibility_seeds(42)
        model = build_custom_cnn(input_shape=(64, 64, 3), num_classes=9)

        train_ds = create_dataset_from_manifest(
            manifest_path=self.train_manifest,
            target_size=(64, 64),
            batch_size=3,
            is_training=True,
            base_dir=self.fixture_path,
        )
        val_ds = create_dataset_from_manifest(
            manifest_path=self.val_manifest,
            target_size=(64, 64),
            batch_size=3,
            is_training=False,
            base_dir=self.fixture_path,
        )

        trainer = ModelTrainer(
            model=model,
            learning_rate=0.001,
            checkpoint_dir=self.fixture_path / "models",
            results_dir=self.fixture_path / "metrics",
            model_name="smoke_test_cnn",
        )
        trainer.compile()

        # Run 1 epoch smoke test
        history = trainer.train(
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=1,
            class_mapping=self.classes,
        )

        self.assertIn("loss", history.history)
        self.assertIn("val_loss", history.history)
        self.assertIn("accuracy", history.history)
        self.assertIn("val_accuracy", history.history)

        # Check that metadata and history JSON files were created
        self.assertTrue((self.fixture_path / "metrics" / "smoke_test_cnn_history.csv").exists())
        self.assertTrue((self.fixture_path / "metrics" / "smoke_test_cnn_history.json").exists())
        self.assertTrue((self.fixture_path / "models" / "smoke_test_cnn_metadata.json").exists())


if __name__ == "__main__":
    unittest.main()
