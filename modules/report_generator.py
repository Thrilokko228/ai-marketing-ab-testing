"""Report and summary export generator for A/B experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.db import DatabaseManager
from modules.performance_metrics import calculate_metrics, format_metric
from utils.csv_handler import export_experiment_csv


class ReportGeneratorModule:
    """Exports Markdown experiment reports and CSV campaign/comparison tables."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def export_experiment_report_markdown(
        self,
        experiment: dict[str, Any],
        analysis: dict[str, Any] | None = None,
    ) -> str:
        ma = calculate_metrics(experiment["metrics"]["A"])
        mb = calculate_metrics(experiment["metrics"]["B"])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = self.db.exports_dir / f"experiment_{experiment['id']}_report_{stamp}.md"

        lines = [
            f"# Experiment Report: {experiment['name']}",
            f"- **ID:** {experiment['id']} | **Type:** {experiment['experiment_type']} | **Status:** {experiment['status']}",
            f"- **Platform:** {experiment['platform']} | **Objective:** {experiment['objective']}",
            f"- **Target Audience:** {experiment['target_audience']}",
            f"- **Dates:** {experiment['start_date']} to {experiment['end_date']}",
            f"- **Sample Data:** {'Yes (Synthetic Demo Data)' if experiment.get('is_sample') else 'No'}",
            "",
            "## Performance Metrics",
            "| Metric | Creative A | Creative B |",
            "| :--- | :--- | :--- |",
            f"| Impressions | {ma['impressions']} | {mb['impressions']} |",
            f"| Clicks | {ma['clicks']} | {mb['clicks']} |",
            f"| Conversions | {ma['conversions']} | {mb['conversions']} |",
            f"| CTR | {format_metric(ma['ctr'], unit='%')} | {format_metric(mb['ctr'], unit='%')} |",
            f"| Conversion Rate | {format_metric(ma['conversion_rate'], unit='%')} | {format_metric(mb['conversion_rate'], unit='%')} |",
            f"| CPC | {format_metric(ma['cpc'], unit='$')} | {format_metric(mb['cpc'], unit='$')} |",
            f"| CPA | {format_metric(ma['cpa'], unit='$')} | {format_metric(mb['cpa'], unit='$')} |",
            f"| ROAS | {format_metric(ma['roas'], unit='x')} | {format_metric(mb['roas'], unit='x')} |",
        ]

        if analysis:
            lines.extend(
                [
                    "",
                    "## Statistical Analysis",
                    f"- **Verdict:** {analysis['verdict']}",
                    f"- **Rationale:** {analysis['rationale']}",
                    f"- **CTR Diff (B - A):** {analysis['ctr_test'].get('diff_b_minus_a')} pp (p={analysis['ctr_test'].get('p_value')})",
                    f"- **CVR Diff (B - A):** {analysis['cvr_test'].get('diff_b_minus_a')} pp (p={analysis['cvr_test'].get('p_value')})",
                    f"- **{analysis['assumptions']}**",
                ]
            )

        dest.write_text("\n".join(lines), encoding="utf-8")
        return str(dest)

    def export_all_summaries_csv(self) -> str:
        exps = self.db.list_experiments()
        rows: list[dict[str, Any]] = []
        for e in exps:
            for lbl in ("A", "B"):
                m = calculate_metrics(e["metrics"][lbl])
                rows.append(
                    {
                        "experiment_id": e["id"],
                        "experiment_name": e["name"],
                        "status": e["status"],
                        "platform": e["platform"],
                        "variant": lbl,
                        "impressions": m["impressions"],
                        "clicks": m["clicks"],
                        "conversions": m["conversions"],
                        "engagements": m["engagements"],
                        "spend": m["spend"],
                        "revenue": m["revenue"],
                        "ctr_pct": m["ctr"] if m["ctr"] is not None else "",
                        "conversion_rate_pct": m["conversion_rate"] if m["conversion_rate"] is not None else "",
                        "cpc": m["cpc"] if m["cpc"] is not None else "",
                        "cpa": m["cpa"] if m["cpa"] is not None else "",
                        "roas": m["roas"] if m["roas"] is not None else "",
                    }
                )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = self.db.exports_dir / f"campaign_summaries_{stamp}.csv"
        fields = [
            "experiment_id",
            "experiment_name",
            "status",
            "platform",
            "variant",
            "impressions",
            "clicks",
            "conversions",
            "engagements",
            "spend",
            "revenue",
            "ctr_pct",
            "conversion_rate_pct",
            "cpc",
            "cpa",
            "roas",
        ]
        return export_experiment_csv(rows, dest, fields)
