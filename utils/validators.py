"""Validation helpers for experiments and campaign performance metrics."""

from __future__ import annotations

from datetime import datetime
from typing import Any


class ValidationError(ValueError):
    """Raised when experiment or metric inputs fail validation."""


def validate_date_str(date_str: str, field_name: str = "Date") -> str:
    cleaned = (date_str or "").strip()
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationError(f"{field_name} must be in YYYY-MM-DD format (got '{date_str}').") from exc
    return cleaned


def validate_experiment_inputs(
    *,
    name: str,
    experiment_type: str,
    objective: str,
    target_audience: str,
    platform: str,
    start_date: str,
    end_date: str,
    creative_a_text: str,
    creative_b_text: str,
    creative_a_image: str = "",
    creative_b_image: str = "",
) -> dict[str, str]:
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValidationError("Experiment name is required.")
    if not (objective or "").strip():
        raise ValidationError("Campaign objective is required.")
    if not (target_audience or "").strip():
        raise ValidationError("Target audience is required.")
    if not (platform or "").strip():
        raise ValidationError("Campaign platform is required.")

    s_date = validate_date_str(start_date, "Start date")
    e_date = validate_date_str(end_date, "End date")
    if e_date < s_date:
        raise ValidationError("End date cannot be earlier than start date.")

    if not (creative_a_text.strip() or creative_a_image.strip()):
        raise ValidationError("Creative A requires either text copy or an uploaded image.")
    if not (creative_b_text.strip() or creative_b_image.strip()):
        raise ValidationError("Creative B requires either text copy or an uploaded image.")

    return {
        "name": clean_name,
        "experiment_type": experiment_type.strip(),
        "objective": objective.strip(),
        "target_audience": target_audience.strip(),
        "platform": platform.strip(),
        "start_date": s_date,
        "end_date": e_date,
    }


def validate_metrics_values(
    *,
    impressions: Any,
    clicks: Any,
    conversions: Any,
    engagements: Any = 0,
    spend: Any = 0.0,
    revenue: Any = 0.0,
) -> dict[str, Any]:
    try:
        imp = int(impressions)
        clk = int(clicks)
        conv = int(conversions)
        eng = int(engagements)
        sp = float(spend)
        rev = float(revenue)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Metric values must be numeric: {exc}") from exc

    if min(imp, clk, conv, eng) < 0 or min(sp, rev) < 0.0:
        raise ValidationError("Metrics cannot contain negative values.")
    if clk > imp:
        raise ValidationError(f"Clicks ({clk}) cannot exceed impressions ({imp}).")
    if conv > clk:
        raise ValidationError(f"Conversions ({conv}) cannot exceed clicks ({clk}).")

    return {
        "impressions": imp,
        "clicks": clk,
        "conversions": conv,
        "engagements": eng,
        "spend": round(sp, 2),
        "revenue": round(rev, 2),
    }
