"""Campaign performance metric calculations with zero-denominator safety.

Explicitly distinguishes between unavailable metrics (`None`, e.g., denominator is 0)
and actual observed zero values (`0.0`).
"""

from __future__ import annotations

from typing import Any


def _safe_divide(numerator: float, denominator: float, multiplier: float = 1.0) -> float | None:
    if denominator <= 0:
        return None
    return (numerator / denominator) * multiplier


def calculate_metrics(raw: dict[str, Any]) -> dict[str, Any]:
    """Compute CTR, Conversion Rate, CPC, CPA, and ROAS safely."""
    impressions = int(raw.get("impressions", 0) or 0)
    clicks = int(raw.get("clicks", 0) or 0)
    conversions = int(raw.get("conversions", 0) or 0)
    engagements = int(raw.get("engagements", 0) or 0)
    spend = float(raw.get("spend", 0.0) or 0.0)
    revenue = float(raw.get("revenue", 0.0) or 0.0)

    ctr = _safe_divide(clicks, impressions, 100.0)
    cvr = _safe_divide(conversions, clicks, 100.0)
    cpc = _safe_divide(spend, clicks, 1.0)
    cpa = _safe_divide(spend, conversions, 1.0)
    roas = _safe_divide(revenue, spend, 1.0)

    return {
        "impressions": impressions,
        "clicks": clicks,
        "conversions": conversions,
        "engagements": engagements,
        "spend": round(spend, 2),
        "revenue": round(revenue, 2),
        "ctr": round(ctr, 4) if ctr is not None else None,
        "conversion_rate": round(cvr, 4) if cvr is not None else None,
        "cpc": round(cpc, 4) if cpc is not None else None,
        "cpa": round(cpa, 4) if cpa is not None else None,
        "roas": round(roas, 4) if roas is not None else None,
    }


def format_metric(value: float | None, *, unit: str = "", decimals: int = 2) -> str:
    """Format a metric while clearly indicating unavailable (zero-denominator) values."""
    if value is None:
        return "N/A (0 denom)"
    if unit == "$":
        return f"${value:,.{decimals}f}"
    if unit == "%":
        return f"{value:.{decimals}f}%"
    if unit == "x":
        return f"{value:.{decimals}f}x"
    return f"{value:.{decimals}f}"
