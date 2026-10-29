"""CLI Entrypoint for training the EcoLens Custom CNN baseline.

Usage:
    python -m ecolens.training.train_custom_cnn --epochs 30 --batch-size 32
    python -m ecolens.training.train_custom_cnn --smoke-test
"""

import argparse
import sys
from pathlib import Path

from ecolens.models.custom_cnn import build_custom_cnn_from_config
from ecolens.training.dataset import create_dataset_from_manifest
from ecolens.training.trainer import ModelTrainer, set_reproducibility_seeds
from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import DATA_MANIFESTS_DIR

logger = get_logger(__name__)


def run_training(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    manifest_dir: Path,
    seed: int = 42,
    smoke_test: bool = False,
) -> None:
    """Execute training pipeline for Custom CNN."""
    config = load_config()
    classes = config.get("dataset", {}).get("classes", [])
    img_size = tuple(config.get("dataset", {}).get("image_size", [224, 224]))

    set_reproducibility_seeds(seed=seed)

    train_manifest = manifest_dir / "train_manifest.csv"
    val_manifest = manifest_dir / "val_manifest.csv"

    if not train_manifest.is_file() or not val_manifest.is_file():
        logger.error(
            "Split manifests missing in %s. Please run Phase 1 first:\n"
            "  python -m ecolens.data.acquisition\n"
            "  python -m ecolens.data.inventory\n"
            "  python -m ecolens.data.splitting",
            manifest_dir,
        )
        sys.exit(1)

    effective_epochs = 1 if smoke_test else epochs
    effective_batch = 4 if smoke_test else batch_size

    logger.info("Initializing Custom CNN model...")
    model = build_custom_cnn_from_config(config)

    logger.info("Building tf.data pipelines...")
    train_ds = create_dataset_from_manifest(
        manifest_path=train_manifest,
        target_size=img_size,
        batch_size=effective_batch,
        is_training=True,
        seed=seed,
    )
    val_ds = create_dataset_from_manifest(
        manifest_path=val_manifest,
        target_size=img_size,
        batch_size=effective_batch,
        is_training=False,
        seed=seed,
    )

    if smoke_test:
        logger.info("SMOKE TEST MODE: Taking 2 batches for fast integration verification.")
        train_ds = train_ds.take(2)
        val_ds = val_ds.take(1)

    trainer = ModelTrainer(
        model=model,
        learning_rate=learning_rate,
        model_name="custom_cnn" if not smoke_test else "custom_cnn_smoke",
    )
    trainer.compile()

    logger.info("Starting training run...")
    trainer.train(
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=effective_epochs,
        class_mapping=classes,
    )
    logger.info("Training pipeline completed successfully.")


def main() -> None:
    """Parse arguments and launch training."""
    setup_logging()
    config = load_config()
    model_cfg = config.get("models", {}).get("custom_cnn", {})
    ds_cfg = config.get("dataset", {})
    proj_cfg = config.get("project", {})

    parser = argparse.ArgumentParser(description="Train Custom CNN baseline for EcoLens AI.")
    parser.add_argument("--epochs", type=int, default=model_cfg.get("epochs", 30), help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=ds_cfg.get("batch_size", 32), help="Batch size")
    parser.add_argument("--lr", type=float, default=model_cfg.get("learning_rate", 0.0005), help="Initial learning rate")
    parser.add_argument("--manifest-dir", type=Path, default=DATA_MANIFESTS_DIR, help="Directory containing split manifests")
    parser.add_argument("--seed", type=int, default=proj_cfg.get("random_seed", 42), help="Random seed")
    parser.add_argument("--smoke-test", action="store_true", help="Execute 1-epoch smoke test on minimal batches")

    args = parser.parse_args()

    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        manifest_dir=args.manifest_dir,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
