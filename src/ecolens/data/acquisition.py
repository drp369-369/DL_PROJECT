"""Dataset acquisition and archive extraction utility for RealWaste.

Handles automated streaming downloads from UCI Machine Learning Repository
with fallback to the official author mirror, safe ZIP extraction, directory
standardization, and clear error diagnostics for manual fallbacks.
"""

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, Tuple

from ecolens.utils.logger import get_logger, setup_logging
from ecolens.utils.paths import DATA_RAW_DIR

logger = get_logger(__name__)

UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"
GITHUB_MIRROR_URL = "https://codeload.github.com/sam-single/realwaste/zip/refs/heads/main"


def download_file(
    url: str,
    output_path: Path,
    chunk_size: int = 1024 * 1024,
    timeout: int = 60,
) -> bool:
    """Download a file over HTTP with progress reporting.

    Args:
        url: Remote file URL.
        output_path: Destination local file path.
        chunk_size: Stream buffer size in bytes.
        timeout: Socket timeout in seconds.

    Returns:
        True if download succeeded, False otherwise.
    """
    logger.info("Connecting to: %s", url)
    headers = {"User-Agent": "EcoLens-AI-Research-Agent/1.0"}
    req = urllib.request.Request(url, headers=headers)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".download")

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            total_bytes = response.headers.get("Content-Length")
            total_size_mb = f"{int(total_bytes) / (1024 * 1024):.1f} MB" if total_bytes else "unknown size"
            logger.info("Content length: %s", total_size_mb)

            downloaded = 0
            start_time = time.time()

            with open(temp_path, "wb") as f_out:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f_out.write(chunk)
                    downloaded += len(chunk)
                    mb_done = downloaded / (1024 * 1024)
                    elapsed = max(time.time() - start_time, 0.001)
                    speed_mbps = mb_done / elapsed
                    if int(mb_done) % 25 == 0 and len(chunk) > 0:
                        logger.info("Downloaded %.1f MB (Speed: %.2f MB/s)...", mb_done, speed_mbps)

            if temp_path.exists():
                temp_path.replace(output_path)
            logger.info("Download completed successfully: %s (Total: %.1f MB)", output_path, downloaded / (1024 * 1024))
            return True

    except Exception as exc:
        logger.warning("Download failed from %s: %s", url, exc)
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        return False


def extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    """Safely extract the ZIP archive and identify the root image folder.

    Args:
        archive_path: Path to .zip file.
        extract_dir: Destination extraction directory.

    Returns:
        Path to the directory containing the 9 class subfolders.
    """
    logger.info("Extracting %s into %s ...", archive_path, extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extract_dir)

    logger.info("Extraction finished. Standardizing directory hierarchy...")

    # Discover where the class folders are located
    candidates = [
        extract_dir / "RealWaste",
        extract_dir / "realwaste-main" / "RealWaste",
        extract_dir,
    ]

    expected_sample_dirs = {"Plastic", "Metal", "Cardboard"}
    dataset_root: Optional[Path] = None

    for cand in candidates:
        if cand.is_dir():
            subdirs = {p.name for p in cand.iterdir() if p.is_dir()}
            if expected_sample_dirs.issubset(subdirs):
                dataset_root = cand
                break

    if dataset_root is None:
        # Recursive search for folder containing class subdirectories
        for p in extract_dir.rglob("*"):
            if p.is_dir():
                subdirs = {c.name for c in p.iterdir() if c.is_dir()}
                if expected_sample_dirs.issubset(subdirs):
                    dataset_root = p
                    break

    if dataset_root is None:
        raise FileNotFoundError(
            f"Extracted archive at {extract_dir} does not contain standard RealWaste class folders."
        )

    logger.info("Resolved RealWaste root directory at: %s", dataset_root)
    return dataset_root


def acquire_realwaste_dataset(
    target_raw_dir: Optional[Path] = None,
    force_download: bool = False,
) -> Path:
    """End-to-end dataset acquisition orchestrator.

    Attempts primary UCI download, falls back to GitHub mirror, and provides
    clear instructions if external access is unavailable.

    Args:
        target_raw_dir: Destination folder for raw data (defaults to data/raw).
        force_download: If True, re-download even if files exist.

    Returns:
        Path to standard RealWaste dataset root containing class directories.
    """
    raw_dir = target_raw_dir or DATA_RAW_DIR
    realwaste_dir = raw_dir / "realwaste"
    archive_path = raw_dir / "realwaste.zip"

    # Check if already present and populated
    if not force_download and realwaste_dir.is_dir():
        expected_sample_dirs = {"Plastic", "Metal", "Cardboard"}
        subdirs = {p.name for p in realwaste_dir.iterdir() if p.is_dir()}
        if expected_sample_dirs.issubset(subdirs):
            logger.info("RealWaste dataset already present at: %s", realwaste_dir)
            return realwaste_dir

    # Check if zip exists
    if not archive_path.is_file() or force_download:
        logger.info("Initiating download for RealWaste dataset...")
        success = download_file(UCI_DATASET_URL, archive_path)
        if not success:
            logger.info("Attempting download from official GitHub mirror...")
            success = download_file(GITHUB_MIRROR_URL, archive_path)

        if not success:
            error_msg = (
                "\n" + "=" * 70 + "\n"
                "AUTOMATED DOWNLOAD FAILED: Unable to reach UCI or GitHub mirror.\n"
                "Manual Acquisition Instructions:\n"
                "1. Download the archive manually from:\n"
                f"   {UCI_DATASET_URL}\n"
                "   or from GitHub mirror:\n"
                "   https://github.com/sam-single/realwaste/archive/refs/heads/main.zip\n"
                f"2. Place the downloaded ZIP file at: {archive_path.resolve()}\n"
                f"3. Run `python -m ecolens.data.acquisition` to extract and verify.\n"
                + "=" * 70
            )
            raise RuntimeError(error_msg)

    # Extract archive
    extracted_root = extract_archive(archive_path, realwaste_dir)
    return extracted_root


def main() -> None:
    """CLI entrypoint for dataset acquisition."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Acquire and extract RealWaste dataset.")
    parser.add_argument("--dest", type=Path, default=DATA_RAW_DIR, help="Destination directory")
    parser.add_argument("--force", action="store_true", help="Force re-download")
    args = parser.parse_args()

    try:
        dataset_path = acquire_realwaste_dataset(target_raw_dir=args.dest, force_download=args.force)
        logger.info("Dataset successfully prepared at: %s", dataset_path)
    except Exception as exc:
        logger.error("Dataset acquisition failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
