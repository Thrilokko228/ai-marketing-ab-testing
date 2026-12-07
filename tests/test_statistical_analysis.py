"""Tests for two-proportion statistical analysis, confidence intervals, MDE, and verdicts."""

from __future__ import annotations

from modules.statistical_analysis import StatisticalAnalysisModule, two_proportion_test


def test_two_proportion_significant_and_insufficient() -> None:
    sig = two_proportion_test(successes_a=100, trials_a=5000, successes_b=180, trials_b=5000)
    assert sig["testable"] is True
    assert sig["sufficient_sample"] is True
    assert sig["significant"] is True
    assert sig["p_value"] < 0.01
    assert sig["ci_low"] > 0

    tie = two_proportion_test(successes_a=50, trials_a=1000, successes_b=52, trials_b=1000)
    assert tie["significant"] is False

    tiny = two_proportion_test(successes_a=1, trials_a=10, successes_b=3, trials_b=10)
    assert tiny["sufficient_sample"] is False
    assert tiny["significant"] is False
    assert len(tiny["warnings"]) >= 1


def test_statistical_analysis_module_verdicts() -> None:
    mod = StatisticalAnalysisModule()

    exp_sig = {
        "id": 1,
        "name": "Headline Test",
        "metrics": {
            "A": {"impressions": 4000, "clicks": 120, "conversions": 12, "engagements": 0, "spend": 200, "revenue": 400},
            "B": {"impressions": 4000, "clicks": 200, "conversions": 36, "engagements": 0, "spend": 200, "revenue": 1200},
        },
    }
    res_sig = mod.analyze_experiment(exp_sig)
    assert res_sig["verdict"] == "B is performing better"

    exp_small = {
        "id": 2,
        "name": "Early Test",
        "metrics": {
            "A": {"impressions": 20, "clicks": 2, "conversions": 0, "engagements": 0, "spend": 5, "revenue": 0},
            "B": {"impressions": 20, "clicks": 5, "conversions": 1, "engagements": 0, "spend": 5, "revenue": 20},
        },
    }
    res_small = mod.analyze_experiment(exp_small)
    assert res_small["verdict"] == "More data is required"

    exp_tie = {
        "id": 3,
        "name": "Close Test",
        "metrics": {
            "A": {"impressions": 2000, "clicks": 100, "conversions": 15, "engagements": 0, "spend": 100, "revenue": 300},
            "B": {"impressions": 2000, "clicks": 104, "conversions": 16, "engagements": 0, "spend": 100, "revenue": 320},
        },
    }
    res_tie = mod.analyze_experiment(exp_tie)
    assert res_tie["verdict"] == "Insufficient evidence"
