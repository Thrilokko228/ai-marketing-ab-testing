"""Tests for CTR, Conversion Rate, CPC, CPA, ROAS, and zero-denominator safety."""

from __future__ import annotations

from modules.performance_metrics import calculate_metrics, format_metric


def test_calculate_metrics_standard() -> None:
    m = calculate_metrics(
        {
            "impressions": 1000,
            "clicks": 50,
            "conversions": 10,
            "engagements": 80,
            "spend": 100.0,
            "revenue": 500.0,
        }
    )
    assert m["ctr"] == 5.0
    assert m["conversion_rate"] == 20.0
    assert m["cpc"] == 2.0
    assert m["cpa"] == 10.0
    assert m["roas"] == 5.0


def test_zero_denominator_vs_actual_zero() -> None:
    # Actual zero CTR when impressions > 0 and clicks == 0
    zero_clicks = calculate_metrics({"impressions": 500, "clicks": 0, "conversions": 0, "spend": 0.0, "revenue": 0.0})
    assert zero_clicks["ctr"] == 0.0
    assert zero_clicks["conversion_rate"] is None  # 0 clicks -> unavailable
    assert zero_clicks["cpc"] is None
    assert zero_clicks["cpa"] is None
    assert zero_clicks["roas"] is None
    assert format_metric(zero_clicks["ctr"], unit="%") == "0.00%"
    assert "N/A" in format_metric(zero_clicks["cpc"], unit="$")
