"""Statistical hypothesis testing for binary A/B marketing outcomes (CTR & CVR)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from modules.performance_metrics import calculate_metrics

MIN_TRIALS_FOR_TEST = 30
MIN_EXPECTED_SUCCESSES = 5.0


def two_proportion_test(
    *,
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Perform a two-proportion z-test with 95% CI, MDE, and sample-size warnings."""
    warnings: list[str] = []

    if trials_a <= 0 or trials_b <= 0:
        return {
            "testable": False,
            "rate_a": None,
            "rate_b": None,
            "diff_b_minus_a": None,
            "ci_low": None,
            "ci_high": None,
            "z_stat": None,
            "p_value": None,
            "significant": False,
            "mde_pct_points": None,
            "recommended_per_variant": None,
            "warnings": ["Both variants require > 0 trials before running statistical testing."],
        }

    p_a = successes_a / trials_a
    p_b = successes_b / trials_b
    diff = p_b - p_a

    p_pool = (successes_a + successes_b) / (trials_a + trials_b)
    se_pool = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / trials_a + 1.0 / trials_b)))
    se_unpooled = math.sqrt(
        max(0.0, (p_a * (1.0 - p_a) / trials_a) + (p_b * (1.0 - p_b) / trials_b))
    )

    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))

    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled

    if se_pool > 0:
        z_stat = diff / se_pool
        p_value = float(2.0 * norm.sf(abs(z_stat)))
    else:
        z_stat = 0.0
        p_value = 1.0

    # Sample size adequacy checks
    if trials_a < MIN_TRIALS_FOR_TEST or trials_b < MIN_TRIALS_FOR_TEST:
        warnings.append(
            f"Low sample size ({trials_a} vs {trials_b} trials); asymptotic normal approximation may be unreliable."
        )
    exp_a_succ = trials_a * p_pool
    exp_b_succ = trials_b * p_pool
    if min(exp_a_succ, exp_b_succ) < MIN_EXPECTED_SUCCESSES:
        warnings.append("Fewer than 5 expected positive events in at least one variant; collect more data.")

    # Approximate MDE (in percentage points) at current harmonic mean sample size
    n_harm = (2.0 * trials_a * trials_b) / (trials_a + trials_b)
    mde_prop = (z_crit + z_beta) * math.sqrt(max(1e-12, 2.0 * p_pool * (1.0 - p_pool) / n_harm))
    mde_pct = min(100.0, mde_prop * 100.0)

    # Recommended sample size per variant to detect a 20% relative lift (min 0.5pp abs)
    base_p = max(0.005, min(0.995, p_pool))
    target_delta = max(0.005, base_p * 0.20)
    p2 = min(0.999, base_p + target_delta)
    p_bar = (base_p + p2) / 2.0
    num = (
        z_crit * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(base_p * (1.0 - base_p) + p2 * (1.0 - p2))
    ) ** 2
    rec_n = int(math.ceil(num / (target_delta**2)))

    sufficient_sample = (trials_a >= MIN_TRIALS_FOR_TEST and trials_b >= MIN_TRIALS_FOR_TEST) and (
        min(exp_a_succ, exp_b_succ) >= MIN_EXPECTED_SUCCESSES
    )
    significant = bool(sufficient_sample and p_value < alpha)

    return {
        "testable": True,
        "sufficient_sample": sufficient_sample,
        "rate_a": round(p_a * 100.0, 4),
        "rate_b": round(p_b * 100.0, 4),
        "diff_b_minus_a": round(diff * 100.0, 4),
        "ci_low": round(ci_low * 100.0, 4),
        "ci_high": round(ci_high * 100.0, 4),
        "z_stat": round(float(z_stat), 4),
        "p_value": round(p_value, 6),
        "significant": significant,
        "mde_pct_points": round(mde_pct, 2),
        "recommended_per_variant": rec_n,
        "warnings": warnings,
    }


class StatisticalAnalysisModule:
    """Runs statistical testing across CTR and Conversion Rate for an A/B experiment."""

    def analyze_experiment(
        self,
        experiment: dict[str, Any],
        *,
        alpha: float = 0.05,
        power: float = 0.80,
        observed_days: int = 7,
    ) -> dict[str, Any]:
        raw_a = experiment["metrics"]["A"]
        raw_b = experiment["metrics"]["B"]
        m_a = calculate_metrics(raw_a)
        m_b = calculate_metrics(raw_b)

        ctr_test = two_proportion_test(
            successes_a=m_a["clicks"],
            trials_a=m_a["impressions"],
            successes_b=m_b["clicks"],
            trials_b=m_b["impressions"],
            alpha=alpha,
            power=power,
        )
        cvr_test = two_proportion_test(
            successes_a=m_a["conversions"],
            trials_a=m_a["clicks"],
            successes_b=m_b["conversions"],
            trials_b=m_b["clicks"],
            alpha=alpha,
            power=power,
        )

        # Determine clear non-overclaiming verdict
        primary = cvr_test if (m_a["clicks"] >= 30 and m_b["clicks"] >= 30) else ctr_test
        if not ctr_test["testable"] or not ctr_test.get("sufficient_sample", False):
            verdict = "More data is required"
            rationale = (
                "Sample sizes or event counts are too small to draw a reliable conclusion. "
                "Do not declare a winner from early fluctuations."
            )
        elif primary["significant"]:
            if (primary["diff_b_minus_a"] or 0.0) > 0:
                verdict = "B is performing better"
            else:
                verdict = "A is performing better"
            rationale = (
                f"Statistically significant difference observed (p={primary['p_value']:.4f} < alpha={alpha:.2f}, "
                f"95% CI [{primary['ci_low']:+.2f}pp, {primary['ci_high']:+.2f}pp])."
            )
        elif ctr_test["significant"]:
            verdict = "B is performing better" if (ctr_test["diff_b_minus_a"] or 0.0) > 0 else "A is performing better"
            rationale = (
                f"CTR difference is statistically significant (p={ctr_test['p_value']:.4f} < {alpha:.2f}); "
                "conversion sample size is still accumulating."
            )
        else:
            verdict = "Insufficient evidence"
            rationale = (
                "Observed differences between A and B fall within normal sampling uncertainty "
                f"(CTR p={ctr_test['p_value']}, CVR p={cvr_test['p_value']})."
            )

        # Duration recommendation based on observed daily impressions
        rec_imp = ctr_test.get("recommended_per_variant") or 1000
        total_imp = m_a["impressions"] + m_b["impressions"]
        avg_daily_per_variant = max(1.0, (total_imp / max(1, observed_days)) / 2.0)
        remaining_imp = max(0, rec_imp - min(m_a["impressions"], m_b["impressions"]))
        est_days_more = int(np.ceil(remaining_imp / avg_daily_per_variant)) if remaining_imp > 0 else 0

        assumptions = (
            "Assumptions & Uncertainty: Two-proportion z-test assumes independent observations, stable traffic split, "
            "and consistent audience mix across A and B. A non-significant result means insufficient evidence rather "
            "than proof that both creatives are identical."
        )

        return {
            "experiment_id": experiment["id"],
            "experiment_name": experiment["name"],
            "metrics_a": m_a,
            "metrics_b": m_b,
            "ctr_test": ctr_test,
            "cvr_test": cvr_test,
            "verdict": verdict,
            "rationale": rationale,
            "estimated_additional_days": est_days_more,
            "assumptions": assumptions,
        }
