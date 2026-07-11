#!/usr/bin/env python3
"""Verify the immutable Zenodo archive and recompute its archived result means.

This command deliberately verifies result tables already present in the Zenodo
record. It does not claim to rerun the models: the fixed earthquake-catalog
snapshot needed for a bit-for-bit model rerun is not included in that record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import BinaryIO
from zipfile import ZipFile

import pandas as pd

ZENODO_DOI = "10.5281/zenodo.18518985"
ARCHIVE_NAME = "radon222_processed_data_20260208.zip"
EXPECTED_ARCHIVE_MD5 = "2136cb84f9770383829c44e6e9cf974b"

RESULT_PATHS = {
    "hindcast": "output/supplementary/no_time_features_results.csv",
    "temporal": "output/supplementary/temporal_cv_results.csv",
    "loso": "output/supplementary/spatial_cv_results.csv",
    "forward": "output/supplementary/forward_chaining_results.csv",
}

# These values are computed directly from the immutable CSVs in the Zenodo
# archive. The displayed precision matches the public reproducibility contract.
EXPECTED_MEANS = {
    "hindcast": 0.191599846,
    "temporal_split_1": -0.900378294,
    "temporal_split_2": -0.469574042,
    "loso": -0.821932496,
    "forward": -0.565550277,
}

DEFAULT_TOLERANCE = 5e-10


class VerificationError(RuntimeError):
    """Raised when archive integrity or an archived result contract fails."""


def _hash_stream(stream: BinaryIO, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def hash_file(path: Path, algorithm: str) -> str:
    with path.open("rb") as stream:
        return _hash_stream(stream, algorithm)


def parse_sha256_manifest(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise VerificationError(f"Malformed SHA256SUMS line {line_number}: {raw_line!r}")
        entries[parts[1].lstrip("*")] = parts[0].lower()
    if not entries:
        raise VerificationError("SHA256SUMS contains no entries")
    return entries


def verify_archive_integrity(archive_path: Path) -> dict[str, str]:
    actual_md5 = hash_file(archive_path, "md5")
    if actual_md5 != EXPECTED_ARCHIVE_MD5:
        raise VerificationError(
            f"Archive MD5 mismatch: expected {EXPECTED_ARCHIVE_MD5}, got {actual_md5}"
        )

    with ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        if "SHA256SUMS" not in names:
            raise VerificationError("Archive is missing SHA256SUMS")
        missing_results = sorted(set(RESULT_PATHS.values()) - names)
        if missing_results:
            raise VerificationError(f"Archive is missing result files: {missing_results}")

        manifest = parse_sha256_manifest(archive.read("SHA256SUMS").decode("utf-8"))
        missing_manifest_files = sorted(set(manifest) - names)
        if missing_manifest_files:
            raise VerificationError(
                f"SHA256SUMS names files absent from archive: {missing_manifest_files}"
            )
        for member, expected_sha256 in manifest.items():
            with archive.open(member) as stream:
                actual_sha256 = _hash_stream(stream, "sha256")
            if actual_sha256 != expected_sha256:
                raise VerificationError(
                    f"SHA256 mismatch for {member}: expected {expected_sha256}, "
                    f"got {actual_sha256}"
                )
    return {"archive_md5": actual_md5, "manifest_entries": str(len(manifest))}


def verify_extracted_integrity(root: Path) -> dict[str, str]:
    manifest_path = root / "SHA256SUMS"
    if not manifest_path.exists():
        raise VerificationError(f"Missing extracted manifest: {manifest_path}")
    manifest = parse_sha256_manifest(manifest_path.read_text(encoding="utf-8"))
    for relative_path, expected_sha256 in manifest.items():
        path = root / relative_path
        if not path.is_file():
            raise VerificationError(f"Missing extracted file: {path}")
        actual_sha256 = hash_file(path, "sha256")
        if actual_sha256 != expected_sha256:
            raise VerificationError(
                f"SHA256 mismatch for {relative_path}: expected {expected_sha256}, "
                f"got {actual_sha256}"
            )
    return {"manifest_entries": str(len(manifest))}


def compute_archived_means(frames: dict[str, pd.DataFrame]) -> dict[str, float]:
    required_columns = {
        "hindcast": {"R_score_no_time"},
        "temporal": {"Split1_R_score", "Split2_R_score"},
        "loso": {"R_score"},
        "forward": {"station", "R_score"},
    }
    for key, columns in required_columns.items():
        missing = columns - set(frames[key].columns)
        if missing:
            raise VerificationError(f"{key} table is missing columns: {sorted(missing)}")

    # Forward chaining is a station-level mean: first average folds within each
    # station, then average the six station means. A simple fold mean is a
    # different estimand and must not be substituted.
    forward_station_means = frames["forward"].groupby("station", sort=False)["R_score"].mean()
    return {
        "hindcast": float(frames["hindcast"]["R_score_no_time"].mean()),
        "temporal_split_1": float(frames["temporal"]["Split1_R_score"].mean()),
        "temporal_split_2": float(frames["temporal"]["Split2_R_score"].mean()),
        "loso": float(frames["loso"]["R_score"].mean()),
        "forward": float(forward_station_means.mean()),
    }


def load_frames_from_archive(archive_path: Path) -> dict[str, pd.DataFrame]:
    with ZipFile(archive_path) as archive:
        return {
            key: pd.read_csv(archive.open(relative_path))
            for key, relative_path in RESULT_PATHS.items()
        }


def load_frames_from_root(root: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for key, relative_path in RESULT_PATHS.items():
        path = root / relative_path
        if not path.is_file():
            raise VerificationError(f"Missing archived result table: {path}")
        frames[key] = pd.read_csv(path)
    return frames


def assert_expected_means(actual: dict[str, float], tolerance: float = DEFAULT_TOLERANCE) -> None:
    for key, expected in EXPECTED_MEANS.items():
        value = actual.get(key)
        if value is None:
            raise VerificationError(f"Missing computed mean: {key}")
        if abs(value - expected) > tolerance:
            raise VerificationError(
                f"Archived mean mismatch for {key}: expected {expected:+.9f}, "
                f"got {value:+.9f} (tolerance={tolerance:g})"
            )


def verify_archive(archive_path: Path, tolerance: float) -> dict[str, object]:
    integrity = verify_archive_integrity(archive_path)
    means = compute_archived_means(load_frames_from_archive(archive_path))
    assert_expected_means(means, tolerance=tolerance)
    return {
        "doi": ZENODO_DOI,
        "source": str(archive_path),
        "integrity": integrity,
        "archived_means": means,
        "status": "verified",
    }


def verify_root(root: Path, tolerance: float) -> dict[str, object]:
    integrity = verify_extracted_integrity(root)
    means = compute_archived_means(load_frames_from_root(root))
    assert_expected_means(means, tolerance=tolerance)
    return {
        "doi": ZENODO_DOI,
        "source": str(root),
        "integrity": integrity,
        "archived_means": means,
        "status": "verified",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify the Zenodo archive and recompute archived result means."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help=f"Path to {ARCHIVE_NAME}")
    source.add_argument(
        "--root", type=Path, help="Directory containing SHA256SUMS and extracted output/"
    )
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.archive is not None:
            result = verify_archive(args.archive.resolve(), tolerance=float(args.tolerance))
        else:
            result = verify_root(args.root.resolve(), tolerance=float(args.tolerance))
    except (OSError, VerificationError) as exc:
        raise SystemExit(f"VERIFICATION FAILED: {exc}") from exc

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Zenodo {result['doi']}: archive integrity verified")
        for key, value in result["archived_means"].items():
            print(f"{key:>18}: {value:+.9f}")
        print("Status: VERIFIED (archived results; no model rerun claim)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
