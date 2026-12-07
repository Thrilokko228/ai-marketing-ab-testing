"""Tests for CSV import validation and malformed file rejection."""

from __future__ import annotations

import pytest

from utils.csv_handler import parse_and_validate_csv
from utils.validators import ValidationError


def test_valid_csv_parsing() -> None:
    raw = (
        "experiment_id,variant,date,impressions,clicks,conversions,spend,revenue\n"
        "1,A,2026-11-01,1000,50,5,45.50,200.00\n"
        "1,B,2026-11-01,1000,70,9,45.50,360.00\n"
    )
    rows = parse_and_validate_csv(raw, is_raw_csv=True)
    assert len(rows) == 2
    assert rows[1]["variant"] == "B"
    assert rows[1]["clicks"] == 70


def test_malformed_csv_rejected() -> None:
    missing_col = "experiment_id,variant,date,impressions\n1,A,2026-11-01,100\n"
    with pytest.raises(ValidationError, match="missing required column"):
        parse_and_validate_csv(missing_col, is_raw_csv=True)

    bad_variant = (
        "experiment_id,variant,date,impressions,clicks,conversions,spend,revenue\n"
        "1,C,2026-11-01,100,10,1,10,20\n"
    )
    with pytest.raises(ValidationError, match="variant must be 'A' or 'B'"):
        parse_and_validate_csv(bad_variant, is_raw_csv=True)

    clicks_gt_impr = (
        "experiment_id,variant,date,impressions,clicks,conversions,spend,revenue\n"
        "1,A,2026-11-01,10,50,1,10,20\n"
    )
    with pytest.raises(ValidationError, match="cannot exceed impressions"):
        parse_and_validate_csv(clicks_gt_impr, is_raw_csv=True)
