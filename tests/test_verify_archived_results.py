from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from scripts.validation.verify_archived_results import (
    EXPECTED_MEANS,
    VerificationError,
    assert_expected_means,
    compute_archived_means,
    parse_sha256_manifest,
    verify_extracted_integrity,
)


def test_compute_archived_means_uses_station_mean_for_forward() -> None:
    frames = {
        "hindcast": pd.DataFrame({"R_score_no_time": [0.1, 0.3]}),
        "temporal": pd.DataFrame(
            {
                "Split1_R_score": [-1.0, -0.5, float("nan")],
                "Split2_R_score": [-0.4, float("nan"), -0.2],
            }
        ),
        "loso": pd.DataFrame({"R_score": [-0.8, -0.6]}),
        "forward": pd.DataFrame(
            {
                "station": ["A", "A", "B"],
                "R_score": [0.0, 0.0, 1.0],
            }
        ),
    }

    means = compute_archived_means(frames)

    assert means == pytest.approx(
        {
            "hindcast": 0.2,
            "temporal_split_1": -0.75,
            "temporal_split_2": -0.3,
            "loso": -0.7,
            "forward": 0.5,
        }
    )


def test_expected_archived_contract_accepts_published_precision() -> None:
    assert_expected_means(EXPECTED_MEANS)


def test_expected_archived_contract_rejects_drift() -> None:
    drifted = dict(EXPECTED_MEANS)
    drifted["hindcast"] += 0.001
    with pytest.raises(VerificationError, match="hindcast"):
        assert_expected_means(drifted)


def test_extracted_sha256_manifest_detects_corruption(tmp_path) -> None:
    payload = tmp_path / "payload.txt"
    payload.write_text("archived result\n", encoding="utf-8")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  payload.txt\n", encoding="utf-8")

    assert verify_extracted_integrity(tmp_path) == {"manifest_entries": "1"}

    payload.write_text("changed\n", encoding="utf-8")
    with pytest.raises(VerificationError, match="SHA256 mismatch"):
        verify_extracted_integrity(tmp_path)


def test_manifest_parser_rejects_malformed_line() -> None:
    with pytest.raises(VerificationError, match="Malformed"):
        parse_sha256_manifest("not-a-checksum file.csv\n")
