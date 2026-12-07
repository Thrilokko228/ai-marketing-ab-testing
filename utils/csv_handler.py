"""CSV import validation and export utilities."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from utils.validators import ValidationError, validate_date_str, validate_metrics_values

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "variant",
    "date",
    "impressions",
    "clicks",
    "conversions",
    "spend",
    "revenue",
)


def parse_and_validate_csv(file_path_or_text: str | Path, *, is_raw_csv: bool = False) -> list[dict[str, Any]]:
    """Parse and strictly validate a campaign metrics CSV file.

    Required columns: experiment_id, variant, date, impressions, clicks, conversions, spend, revenue.
    Optional column: engagements.
    """
    if is_raw_csv:
        content = str(file_path_or_text)
    else:
        path = Path(file_path_or_text)
        if not path.exists():
            raise ValidationError(f"CSV file not found: {path}")
        content = path.read_text(encoding="utf-8-sig")

    if not content.strip():
        raise ValidationError("Uploaded CSV file is empty.")

    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        raise ValidationError("CSV file is missing a header row.")

    normalized_headers = {h.strip().lower() for h in reader.fieldnames if h}
    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in normalized_headers]
    if missing:
        raise ValidationError(f"Malformed CSV: missing required column(s): {', '.join(missing)}")

    rows: list[dict[str, Any]] = []
    for line_no, raw_row in enumerate(reader, start=2):
        row = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k}
        if not any(row.values()):
            continue

        try:
            exp_id = int(row["experiment_id"])
        except ValueError as exc:
            raise ValidationError(f"Row {line_no}: invalid experiment_id '{row.get('experiment_id')}'.") from exc

        variant = row.get("variant", "").upper()
        if variant not in ("A", "B"):
            raise ValidationError(f"Row {line_no}: variant must be 'A' or 'B' (got '{row.get('variant')}').")

        date_str = validate_date_str(row.get("date", ""), field_name=f"Row {line_no} date")
        try:
            metrics = validate_metrics_values(
                impressions=row["impressions"],
                clicks=row["clicks"],
                conversions=row["conversions"],
                engagements=row.get("engagements") or 0,
                spend=row["spend"],
                revenue=row["revenue"],
            )
        except ValidationError as exc:
            raise ValidationError(f"Row {line_no}: {exc}") from exc

        rows.append(
            {
                "experiment_id": exp_id,
                "variant": variant,
                "date": date_str,
                **metrics,
            }
        )

    if not rows:
        raise ValidationError("CSV contained a header but no data rows.")
    return rows


def export_experiment_csv(rows: list[dict[str, Any]], dest_path: str | Path, fieldnames: list[str]) -> str:
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return str(dest)
