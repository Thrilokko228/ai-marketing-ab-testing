"""Dashboard KPI aggregation and Plotly analytics charts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from database.db import DatabaseManager
from modules.performance_metrics import calculate_metrics


class AnalyticsModule:
    """Aggregates portfolio KPIs and renders Plotly charts across experiments."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get_portfolio_kpis(self) -> dict[str, Any]:
        exps = self.db.list_experiments()
        total_exp = len(exps)
        active_exp = sum(1 for e in exps if e["status"] == "active")
        completed_exp = sum(1 for e in exps if e["status"] == "completed")

        total_imp = total_clk = total_conv = 0
        total_spend = total_rev = 0.0
        best_list: list[dict[str, Any]] = []

        for e in exps:
            ma = calculate_metrics(e["metrics"]["A"])
            mb = calculate_metrics(e["metrics"]["B"])
            e_imp = ma["impressions"] + mb["impressions"]
            e_clk = ma["clicks"] + mb["clicks"]
            e_conv = ma["conversions"] + mb["conversions"]
            e_sp = ma["spend"] + mb["spend"]
            e_rev = ma["revenue"] + mb["revenue"]
            total_imp += e_imp
            total_clk += e_clk
            total_conv += e_conv
            total_spend += e_sp
            total_rev += e_rev
            roas = (e_rev / e_sp) if e_sp > 0 else None
            ctr = (e_clk / e_imp * 100.0) if e_imp > 0 else None
            best_list.append(
                {
                    "id": e["id"],
                    "name": e["name"],
                    "status": e["status"],
                    "roas": roas,
                    "ctr": ctr,
                    "conversions": e_conv,
                }
            )

        avg_ctr = (total_clk / total_imp * 100.0) if total_imp > 0 else None
        avg_cvr = (total_conv / total_clk * 100.0) if total_clk > 0 else None
        best_list.sort(key=lambda x: (x["conversions"], x["ctr"] or 0.0), reverse=True)

        return {
            "total_experiments": total_exp,
            "active_experiments": active_exp,
            "completed_experiments": completed_exp,
            "total_impressions": total_imp,
            "total_clicks": total_clk,
            "total_conversions": total_conv,
            "average_ctr": round(avg_ctr, 2) if avg_ctr is not None else None,
            "average_cvr": round(avg_cvr, 2) if avg_cvr is not None else None,
            "total_spend": round(total_spend, 2),
            "total_revenue": round(total_rev, 2),
            "best_experiments": best_list[:5],
        }

    @staticmethod
    def _empty_fig(title: str, msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig.update_layout(title=title, template="plotly_white", height=320)
        return fig

    def build_ctr_cvr_comparison_chart(self, experiment: dict[str, Any] | None = None) -> tuple[go.Figure, go.Figure]:
        if not experiment:
            exps = self.db.list_experiments()
            if not exps:
                return (
                    self._empty_fig("CTR Comparison (A vs B)", "No experiments yet."),
                    self._empty_fig("Conversion Rate Comparison (A vs B)", "No experiments yet."),
                )
            names, ctrs_a, ctrs_b, cvrs_a, cvrs_b = [], [], [], [], []
            for e in exps[:8]:
                ma = calculate_metrics(e["metrics"]["A"])
                mb = calculate_metrics(e["metrics"]["B"])
                names.append(e["name"][:22])
                ctrs_a.append(ma["ctr"] or 0.0)
                ctrs_b.append(mb["ctr"] or 0.0)
                cvrs_a.append(ma["conversion_rate"] or 0.0)
                cvrs_b.append(mb["conversion_rate"] or 0.0)
        else:
            ma = calculate_metrics(experiment["metrics"]["A"])
            mb = calculate_metrics(experiment["metrics"]["B"])
            names = [experiment["name"][:28]]
            ctrs_a = [ma["ctr"] or 0.0]
            ctrs_b = [mb["ctr"] or 0.0]
            cvrs_a = [ma["conversion_rate"] or 0.0]
            cvrs_b = [mb["conversion_rate"] or 0.0]

        ctr_fig = go.Figure(
            data=[
                go.Bar(name="Creative A", x=names, y=ctrs_a, marker_color="#3b82f6"),
                go.Bar(name="Creative B", x=names, y=ctrs_b, marker_color="#10b981"),
            ]
        )
        ctr_fig.update_layout(title="CTR Comparison (%)", barmode="group", template="plotly_white", height=320)

        cvr_fig = go.Figure(
            data=[
                go.Bar(name="Creative A", x=names, y=cvrs_a, marker_color="#6366f1"),
                go.Bar(name="Creative B", x=names, y=cvrs_b, marker_color="#f59e0b"),
            ]
        )
        cvr_fig.update_layout(title="Conversion Rate Comparison (%)", barmode="group", template="plotly_white", height=320)
        return ctr_fig, cvr_fig

    def build_spend_and_trend_charts(self, experiment_id: int | None = None) -> tuple[go.Figure, go.Figure]:
        exps = self.db.list_experiments()
        if not exps:
            return (
                self._empty_fig("Spend vs Revenue Comparison", "No spend data yet."),
                self._empty_fig("Performance Over Time", "No daily performance records yet."),
            )

        names, spends, revenues = [], [], []
        for e in exps[:8]:
            ma = calculate_metrics(e["metrics"]["A"])
            mb = calculate_metrics(e["metrics"]["B"])
            names.append(e["name"][:22])
            spends.append(ma["spend"] + mb["spend"])
            revenues.append(ma["revenue"] + mb["revenue"])

        spend_fig = go.Figure(
            data=[
                go.Bar(name="Spend ($)", x=names, y=spends, marker_color="#ef4444"),
                go.Bar(name="Revenue ($)", x=names, y=revenues, marker_color="#22c55e"),
            ]
        )
        spend_fig.update_layout(title="Campaign Spend vs Revenue", barmode="group", template="plotly_white", height=320)

        daily = self.db.get_daily_performance(experiment_id)
        if not daily:
            trend_fig = self._empty_fig("Performance Over Time", "Import CSV or load sample data for daily trends.")
        else:
            df = pd.DataFrame(daily)
            trend_fig = go.Figure()
            for var, color in (("A", "#3b82f6"), ("B", "#10b981")):
                sub = df[df["variant_label"] == var].groupby("perf_date", as_index=False)[["clicks", "impressions"]].sum()
                if not sub.empty:
                    sub["ctr"] = sub.apply(lambda r: (r["clicks"] / r["impressions"] * 100.0) if r["impressions"] > 0 else 0.0, axis=1)
                    trend_fig.add_trace(
                        go.Scatter(x=sub["perf_date"], y=sub["ctr"], mode="lines+markers", name=f"Variant {var} CTR %", line_color=color)
                    )
            trend_fig.update_layout(title="CTR Trend Over Time (%)", xaxis_title="Date", yaxis_title="CTR (%)", template="plotly_white", height=320)

        return spend_fig, trend_fig
