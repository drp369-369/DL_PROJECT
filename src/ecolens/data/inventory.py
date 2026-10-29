"""Comprehensive dataset inventory and integrity auditor for EcoLens AI.

Recursively scans image datasets, inspects image dimensions and color modes,
detects corrupted or truncated images, identifies unexpected or empty class directories,
and computes cryptographic (SHA-256) and perceptual (dHash) duplicate clusters.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
from PIL import Image, UnidentifiedImageError

from ecolens.utils.config import load_config
from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import (
    DATA_MANIFESTS_DIR,
    DATA_RAW_DIR,
    PROJECT_ROOT,
)

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 checksum of raw file bytes."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute difference hash (dHash) for near-duplicate identification.

    Resizes image to (hash_size + 1, hash_size), converts to grayscale,
    and computes binary differences across adjacent pixels.
    """
    try:
        resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(resized)
        diff = []
        for row in range(hash_size):
            for col in range(hash_size):
                diff.append("1" if arr[row, col] > arr[row, col + 1] else "0")
        decimal_val = int("".join(diff), 2)
        return f"{decimal_val:016x}"
    except Exception:
        return ""


def hamming_distance(hash1: str, hash2: str) -> int:
    """Calculate the Hamming distance between two hex hashes."""
    if not hash1 or not hash2 or len(hash1) != len(hash2):
        return 999
    val1 = int(hash1, 16)
    val2 = int(hash2, 16)
    xor = val1 ^ val2
    return bin(xor).count("1")


@dataclass
class ImageRecord:
    """Record representing a single audited image."""
    relative_path: str
    filename: str
    class_label: str
    format: str
    file_size_bytes: int
    width: Optional[int]
    height: Optional[int]
    channels: Optional[int]
    mode: Optional[str]
    sha256: str
    dhash: str
    is_valid: bool
    error: Optional[str] = None


class DatasetAuditor:
    """Performs deep file inspection, integrity checks, and duplicate clustering."""

    def __init__(
        self,
        dataset_dir: Path,
        expected_classes: Optional[List[str]] = None,
        near_duplicate_threshold: int = 2,
    ):
        self.dataset_dir = dataset_dir.resolve()
        self.expected_classes = expected_classes or []
        self.near_duplicate_threshold = near_duplicate_threshold
        self.records: List[ImageRecord] = []
        self.empty_dirs: List[str] = []
        self.unexpected_classes: List[str] = []

    def audit_image(self, file_path: Path) -> ImageRecord:
        """Inspect and validate a single image file."""
        rel_path = str(file_path.relative_to(PROJECT_ROOT if PROJECT_ROOT in file_path.parents else self.dataset_dir))
        class_label = file_path.parent.name
        file_size = file_path.stat().st_size
        file_ext = file_path.suffix.lower()

        sha256 = compute_sha256(file_path)

        # Integrity verification via Pillow
        try:
            with Image.open(file_path) as img:
                img.verify()

            # Re-open to read dimensions and pixel data
            with Image.open(file_path) as img:
                width, height = img.size
                mode = img.mode
                channels = len(img.getbands())
                img.load()  # Catches truncated or corrupt JPEG buffers
                dhash = compute_dhash(img)

            return ImageRecord(
                relative_path=rel_path,
                filename=file_path.name,
                class_label=class_label,
                format=file_ext,
                file_size_bytes=file_size,
                width=width,
                height=height,
                channels=channels,
                mode=mode,
                sha256=sha256,
                dhash=dhash,
                is_valid=True,
                error=None,
            )

        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            return ImageRecord(
                relative_path=rel_path,
                filename=file_path.name,
                class_label=class_label,
                format=file_ext,
                file_size_bytes=file_size,
                width=None,
                height=None,
                channels=None,
                mode=None,
                sha256=sha256,
                dhash="",
                is_valid=False,
                error=str(exc),
            )

    def scan_dataset(self) -> List[ImageRecord]:
        """Scan dataset directory recursively and collect all image records."""
        logger.info("Scanning dataset root at: %s", self.dataset_dir)
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

        all_files: List[Path] = []
        subdirs_found: Set[str] = set()

        for item in self.dataset_dir.iterdir():
            if item.is_dir():
                subdirs_found.add(item.name)
                files_in_dir = [
                    f for f in item.rglob("*")
                    if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
                ]
                if not files_in_dir:
                    self.empty_dirs.append(item.name)
                all_files.extend(files_in_dir)

        # If files were directly inside dataset_dir rather than subfolders
        if not all_files:
            all_files = [
                f for f in self.dataset_dir.rglob("*")
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            for f in all_files:
                subdirs_found.add(f.parent.name)

        if self.expected_classes:
            self.unexpected_classes = sorted(list(subdirs_found - set(self.expected_classes)))

        logger.info("Discovered %d candidate image files across %d subdirectories.", len(all_files), len(subdirs_found))

        records: List[ImageRecord] = []
        for idx, f in enumerate(all_files, start=1):
            records.append(self.audit_image(f))
            if idx % 500 == 0 or idx == len(all_files):
                logger.info("Audited %d / %d images...", idx, len(all_files))

        self.records = records
        return records

    def find_duplicate_clusters(self) -> Tuple[Dict[str, List[str]], List[Tuple[str, str, int]]]:
        """Detect exact duplicate clusters (SHA-256) and near-duplicate pairs (dHash)."""
        exact_clusters: Dict[str, List[str]] = {}
        for rec in self.records:
            if rec.is_valid:
                exact_clusters.setdefault(rec.sha256, []).append(rec.relative_path)

        # Keep only hashes with > 1 file
        exact_duplicates = {k: v for k, v in exact_clusters.items() if len(v) > 1}

        # Near duplicates via pairwise Hamming distance on dHash
        near_duplicates: List[Tuple[str, str, int]] = []
        valid_dhashes = [(r.relative_path, r.dhash) for r in self.records if r.is_valid and r.dhash]

        # Optimize: compare within clusters having distinct sha256
        n = len(valid_dhashes)
        if n < 5000:
            for i in range(n):
                path_a, hash_a = valid_dhashes[i]
                for j in range(i + 1, n):
                    path_b, hash_b = valid_dhashes[j]
                    dist = hamming_distance(hash_a, hash_b)
                    if 0 < dist <= self.near_duplicate_threshold:
                        near_duplicates.append((path_a, path_b, dist))

        return exact_duplicates, near_duplicates

    def generate_inventory_report(
        self,
        output_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Aggregate audit statistics, save outputs, and return summary dict."""
        out_dir = output_dir or DATA_MANIFESTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame([asdict(r) for r in self.records])
        csv_path = out_dir / "dataset_inventory.csv"
        json_path = out_dir / "dataset_inventory.json"
        summary_md_path = out_dir / "dataset_summary.md"

        df.to_csv(csv_path, index=False)

        exact_dups, near_dups = self.find_duplicate_clusters()

        valid_df = df[df["is_valid"]]
        corrupt_df = df[~df["is_valid"]]

        class_counts = valid_df["class_label"].value_counts().to_dict() if not valid_df.empty else {}
        total_valid = len(valid_df)
        total_corrupt = len(corrupt_df)

        resolutions = (
            valid_df[["width", "height"]].drop_duplicates().to_dict(orient="records")
            if not valid_df.empty else []
        )
        modes = valid_df["mode"].value_counts().to_dict() if not valid_df.empty else {}

        summary: Dict[str, Any] = {
            "dataset_root": str(self.dataset_dir),
            "total_images_scanned": len(self.records),
            "valid_images": total_valid,
            "corrupt_images": total_corrupt,
            "class_distribution": class_counts,
            "empty_directories": self.empty_dirs,
            "unexpected_classes": self.unexpected_classes,
            "distinct_resolutions": resolutions,
            "color_modes": modes,
            "exact_duplicate_groups_count": len(exact_dups),
            "exact_duplicate_files_count": sum(len(v) for v in exact_dups.values()),
            "near_duplicate_pairs_count": len(near_dups),
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Build Markdown summary
        md_lines = [
            "# EcoLens AI — Dataset Audit & Inventory Summary\n",
            f"- **Dataset Path:** `{self.dataset_dir}`",
            f"- **Total Scanned Images:** {len(self.records)}",
            f"- **Valid Images:** {total_valid}",
            f"- **Corrupted / Unreadable Images:** {total_corrupt}",
            f"- **Exact Duplicate Groups:** {len(exact_dups)} ({summary['exact_duplicate_files_count']} images total)",
            f"- **Near-Duplicate Pairs:** {len(near_dups)}",
            f"- **Empty Directories:** {self.empty_dirs or 'None'}",
            f"- **Unexpected Labels:** {self.unexpected_classes or 'None'}\n",
            "## Class Distribution\n",
            "| Class Label | Image Count | Percentage |",
            "| :--- | :---: | :---: |",
        ]

        for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            pct = (count / total_valid * 100) if total_valid > 0 else 0
            md_lines.append(f"| {cls_name} | {count} | {pct:.2f}% |")

        if not corrupt_df.empty:
            md_lines.extend([
                "\n## Corrupted Images Encountered\n",
                "| File Path | Error Reason |",
                "| :--- | :--- |",
            ])
            for _, row in corrupt_df.iterrows():
                md_lines.append(f"| `{row['relative_path']}` | {row['error']} |")

        md_content = "\n".join(md_lines) + "\n"
        with open(summary_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        logger.info("Machine-readable inventory saved to: %s & %s", csv_path, json_path)
        logger.info("Human-readable summary saved to: %s", summary_md_path)

        return summary


def run_inventory(
    dataset_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Helper function to execute audit and inventory."""
    config = load_config()
    classes = config.get("dataset", {}).get("classes", [])

    ds_dir = dataset_dir
    if ds_dir is None:
        raw_candidates = [
            DATA_RAW_DIR / "realwaste" / "RealWaste",
            DATA_RAW_DIR / "realwaste",
            DATA_RAW_DIR / "RealWaste",
            DATA_RAW_DIR,
        ]
        for c in raw_candidates:
            if c.is_dir() and any((c / cls).is_dir() for cls in ["Plastic", "Metal", "Cardboard"]):
                ds_dir = c
                break

    if ds_dir is None:
        ds_dir = DATA_RAW_DIR / "realwaste"

    auditor = DatasetAuditor(dataset_dir=ds_dir, expected_classes=classes)
    auditor.scan_dataset()
    return auditor.generate_inventory_report(output_dir=output_dir)


def main() -> None:
    """CLI entrypoint for dataset inventory."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Audit and inventory image dataset.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Root folder of images.")
    parser.add_argument("--out-dir", type=Path, default=DATA_MANIFESTS_DIR, help="Output manifest folder.")
    args = parser.parse_args()

    run_inventory(dataset_dir=args.data_dir, output_dir=args.out_dir)


if __name__ == "__main__":
    main()
