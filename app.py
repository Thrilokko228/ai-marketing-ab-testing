"""AI Marketing A/B Testing Platform — Main Gradio Application.

Independent marketing experimentation, analytics, and statistical A/B testing
platform built with Google Gen AI SDK (`google-genai`), Gradio 6, Plotly, Pandas,
NumPy, SciPy, Pillow, and SQLite.
"""

from __future__ import annotations

import inspect
import os
from typing import Any

import gradio as gr
from dotenv import load_dotenv

from database.db import DatabaseManager
from modules.analytics import AnalyticsModule
from modules.experiment_manager import EXPERIMENT_TYPES, PLATFORMS, ExperimentManager
from modules.marketing_generator import COPY_TYPES, MarketingGeneratorModule, compute_text_diff_summary
from modules.performance_metrics import calculate_metrics, format_metric
from modules.report_generator import ReportGeneratorModule
from modules.statistical_analysis import StatisticalAnalysisModule
from services.gemini_client import DEFAULT_TEXT_MODELS, GeminiAPIError, GeminiClientService
from utils.csv_handler import parse_and_validate_csv
from utils.validators import ValidationError

load_dotenv()

CUSTOM_CSS = """
.ab-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 10px;
}
.ab-header h1 { margin: 0 0 6px 0; font-size: 1.65rem; color: #ffffff; }
.ab-header p { margin: 0; color: #dbeafe; font-size: 0.95rem; }
.quickstart-banner {
    background: linear-gradient(90deg, rgba(30, 58, 138, 0.14), rgba(16, 185, 129, 0.14));
    border: 1px solid rgba(59, 130, 246, 0.35);
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    font-size: 0.93rem;
}
.qs-step {
    background: rgba(37, 99, 235, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.35);
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 600;
}
"""


class MarketingPlatformServices:
    """Dependency container for AI Marketing A/B Testing Platform."""

    def __init__(self, db_path: str | None = None, storage_dir: str | None = None) -> None:
        self.db = DatabaseManager(db_path=db_path, storage_dir=storage_dir)
        self.gemini = GeminiClientService()
        self.manager = ExperimentManager(self.db)
        self.marketing_gen = MarketingGeneratorModule(self.db, self.gemini)
        self.stats = StatisticalAnalysisModule()
        self.analytics = AnalyticsModule(self.db)
        self.reports = ReportGeneratorModule(self.db)


def _format_dashboard_kpis(svc: MarketingPlatformServices) -> str:
    k = svc.analytics.get_portfolio_kpis()
    avg_ctr = f"{k['average_ctr']:.2f}%" if k["average_ctr"] is not None else "N/A (0 impressions)"
    avg_cvr = f"{k['average_cvr']:.2f}%" if k["average_cvr"] is not None else "N/A (0 clicks)"
    return (
        "### Portfolio A/B Testing KPIs\n"
        "| Metric | Value | Metric | Value |\n"
        "| :--- | :--- | :--- | :--- |\n"
        f"| **Total Experiments** | {k['total_experiments']} | **Active / Completed** | {k['active_experiments']} / {k['completed_experiments']} |\n"
        f"| **Total Impressions** | {k['total_impressions']:,} | **Total Clicks** | {k['total_clicks']:,} |\n"
        f"| **Total Conversions** | {k['total_conversions']:,} | **Average CTR** | {avg_ctr} |\n"
        f"| **Average CVR** | {avg_cvr} | **Campaign Spend / Revenue** | ${k['total_spend']:,.2f} / ${k['total_revenue']:,.2f} |"
    )


def _experiment_choices(svc: MarketingPlatformServices) -> list[str]:
    return [f"#{e['id']} — {e['name']} ({e['status']})" for e in svc.db.list_experiments()]


def _parse_exp_choice(choice: str | None) -> int | None:
    if not choice or not choice.startswith("#"):
        return None
    try:
        return int(choice.split("—")[0].strip().lstrip("#"))
    except ValueError:
        return None


def create_app(services: MarketingPlatformServices | None = None) -> tuple[gr.Blocks, MarketingPlatformServices]:
    svc = services or MarketingPlatformServices()
    settings = svc.db.get_all_settings()

    blocks_kwargs: dict[str, Any] = {"title": "AI Marketing A/B Testing Platform"}
    sig = inspect.signature(gr.Blocks.__init__)
    if "theme" in sig.parameters:
        blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
    if "css" in sig.parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    def _refresh_exp_dropdowns():
        choices = _experiment_choices(svc)
        val = choices[0] if choices else None
        return (
            gr.Dropdown(choices=choices, value=val),
            gr.Dropdown(choices=choices, value=val),
            gr.Dropdown(choices=choices, value=val),
        )

    def _history_rows(status_filter: str = "All", search: str = ""):
        rows = []
        for e in svc.db.list_experiments(status=status_filter, search=search):
            ma = calculate_metrics(e["metrics"]["A"])
            mb = calculate_metrics(e["metrics"]["B"])
            rows.append(
                [
                    e["id"],
                    e["name"],
                    e["experiment_type"],
                    e["platform"],
                    e["status"],
                    "Sample" if e["is_sample"] else "User",
                    format_metric(ma["ctr"], unit="%"),
                    format_metric(mb["ctr"], unit="%"),
                    f"{e['start_date']} to {e['end_date']}",
                ]
            )
        return rows

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="ab-header">
                <h1>AI Marketing A/B Testing Platform</h1>
                <p>Marketing Experimentation, Performance Metrics, Two-Proportion Statistical Testing &amp; Gemini Creative Intelligence</p>
            </div>
            <div class="quickstart-banner">
                <strong>Quick-Start Guide:</strong>
                <span class="qs-step">1. Define Variant A &amp; B</span>
                <span>&rarr;</span>
                <span class="qs-step">2. Enter Campaign Numbers</span>
                <span>&rarr;</span>
                <span class="qs-step">3. View Statistical Winner</span>
            </div>
            """
        )

        with gr.Tabs(selected="tab_dashboard") as main_tabs:
            # 1. DASHBOARD
            with gr.Tab("Dashboard", id="tab_dashboard"):
                dash_kpis = gr.Markdown(_format_dashboard_kpis(svc))
                with gr.Row():
                    dash_refresh_btn = gr.Button("Refresh Dashboard", variant="primary")
                    dash_sample_btn = gr.Button("Load Sample Demo Data (Clearly Labelled)")
                    dash_new_btn = gr.Button("Create New Experiment")
                dash_status = gr.Markdown("")
                ctr_fig0, cvr_fig0 = svc.analytics.build_ctr_cvr_comparison_chart()
                spend_fig0, trend_fig0 = svc.analytics.build_spend_and_trend_charts()
                with gr.Row():
                    dash_ctr_plot = gr.Plot(value=ctr_fig0)
                    dash_cvr_plot = gr.Plot(value=cvr_fig0)
                with gr.Row():
                    dash_spend_plot = gr.Plot(value=spend_fig0)
                    dash_trend_plot = gr.Plot(value=trend_fig0)
                gr.Markdown("#### Best-Performing Experiments")
                dash_best_df = gr.Dataframe(
                    headers=["ID", "Experiment", "Status", "Conversions", "Overall CTR %", "ROAS"],
                    value=[
                        [
                            b["id"],
                            b["name"],
                            b["status"],
                            b["conversions"],
                            format_metric(b["ctr"], unit="%"),
                            format_metric(b["roas"], unit="x"),
                        ]
                        for b in svc.analytics.get_portfolio_kpis()["best_experiments"]
                    ],
                    interactive=False,
                )

            # 2. CREATE EXPERIMENT
            with gr.Tab("Create Experiment", id="tab_create"):
                with gr.Row():
                    ce_fill_sample_btn = gr.Button("Fill Sample Data")
                    ce_type_hint = gr.Markdown(
                        "Tip: Select **Image advertisement comparison** to upload & preview image ads side by side."
                    )
                with gr.Row():
                    ce_name = gr.Textbox(label="Experiment Name *", placeholder="e.g. Q4 Pricing Headline A/B Test")
                    ce_type = gr.Dropdown(choices=EXPERIMENT_TYPES, value=EXPERIMENT_TYPES[0], label="Experiment Type *")
                with gr.Row():
                    ce_objective = gr.Textbox(label="Campaign Objective *", placeholder="e.g. Maximize free trial signups")
                    ce_audience = gr.Textbox(label="Target Audience *", placeholder="e.g. SaaS Founders & Marketing Leads")
                    ce_platform = gr.Dropdown(
                        choices=PLATFORMS,
                        value=settings.get("default_platform", "Meta Ads"),
                        allow_custom_value=True,
                        label="Campaign Platform *",
                    )
                ce_desc = gr.Textbox(label="Campaign Description (Optional)", placeholder="Brief context on what hypothesis this A/B test evaluates...", lines=2)
                with gr.Row():
                    ce_start = gr.Textbox(label="Start Date (YYYY-MM-DD) *", value="2026-12-01")
                    ce_end = gr.Textbox(label="End Date (YYYY-MM-DD) *", value="2026-12-15")
                with gr.Row():
                    with gr.Column():
                        ce_a_text = gr.Textbox(
                            label="Variant A (Control — Headline, Copy, or Visual Concept) *",
                            placeholder="e.g., Automate Weekly Reporting in Minutes — Start Your Free Trial Today",
                            lines=4,
                        )
                        ce_a_img = gr.Image(
                            label="Variant A (Control) — Image Upload (Optional)",
                            type="filepath",
                            visible=True,
                        )
                    with gr.Column():
                        ce_b_text = gr.Textbox(
                            label="Variant B (Challenger — Headline, Copy, or Visual Concept) *",
                            placeholder="e.g., Cut Reporting Time by 60% — Try Free for 14 Days (No Card Needed)",
                            lines=4,
                        )
                        ce_b_img = gr.Image(
                            label="Variant B (Challenger) — Image Upload (Optional)",
                            type="filepath",
                            visible=True,
                        )
                gr.Markdown("#### Side-by-Side Variant Preview")
                with gr.Row():
                    ce_preview_a_md = gr.Markdown("**Variant A (Control):** _Enter copy or upload an image above_")
                    ce_preview_b_md = gr.Markdown("**Variant B (Challenger):** _Enter copy or upload an image above_")
                with gr.Row():
                    ce_save_draft_btn = gr.Button("Create as Draft")
                    ce_save_active_btn = gr.Button("Create & Activate Experiment", variant="primary")
                ce_status = gr.Markdown("")

            # 3. CREATIVE COMPARISON
            with gr.Tab("Creative Comparison", id="tab_creative_cmp"):
                init_choices = _experiment_choices(svc)
                cc_exp = gr.Dropdown(
                    choices=init_choices,
                    value=init_choices[0] if init_choices else None,
                    label="Select Experiment",
                )
                cc_load_btn = gr.Button("Load Variants & Diff")
                with gr.Row():
                    cc_a_md = gr.Markdown("**Variant A (Control):** —")
                    cc_b_md = gr.Markdown("**Variant B (Challenger):** —")
                with gr.Row():
                    cc_a_img = gr.Image(label="Variant A (Control) Image", interactive=False)
                    cc_b_img = gr.Image(label="Variant B (Challenger) Image", interactive=False)
                cc_diff_md = gr.Markdown("")
                cc_qual_btn = gr.Button("Get Gemini Qualitative Review", variant="primary")
                cc_qual_md = gr.Markdown("")

            # 4. MARKETING COPY GENERATOR
            with gr.Tab("Marketing Copy Generator", id="tab_copy_gen"):
                with gr.Row():
                    mg_brief = gr.Textbox(label="Product / Campaign Brief *", lines=3, placeholder="Describe your product, offer, and key customer benefit...")
                    mg_type = gr.Dropdown(choices=COPY_TYPES, value=COPY_TYPES[0], label="Marketing Copy Type")
                with gr.Row():
                    mg_obj = gr.Textbox(label="Campaign Objective", value="Increase conversions")
                    mg_aud = gr.Textbox(label="Target Audience", value="Growth-focused small business owners")
                    mg_plat = gr.Dropdown(choices=PLATFORMS, value="Meta Ads", allow_custom_value=True, label="Platform")
                    mg_tone = gr.Textbox(label="Brand Tone", value="Clear, confident, benefit-led")
                with gr.Row():
                    mg_gen_btn = gr.Button("Generate Variant A & B with Gemini", variant="primary")
                    mg_fill_sample_btn = gr.Button("Fill Sample Data")
                    mg_send_btn = gr.Button("Use in Create Experiment")
                mg_status = gr.Markdown("")
                with gr.Row():
                    mg_out_a = gr.Textbox(
                        label="Variant A (Control — Headline, Copy, or Visual Concept)",
                        placeholder="Generated Control variant will appear here...",
                        lines=5,
                    )
                    mg_out_b = gr.Textbox(
                        label="Variant B (Challenger — Headline, Copy, or Visual Concept)",
                        placeholder="Generated Challenger variant will appear here...",
                        lines=5,
                    )
                mg_feedback_md = gr.Markdown("")

            # 5. PERFORMANCE ANALYTICS
            with gr.Tab("Performance Analytics", id="tab_perf"):
                with gr.Row():
                    pa_exp = gr.Dropdown(
                        choices=init_choices,
                        value=init_choices[0] if init_choices else None,
                        label="Select Experiment",
                        scale=3,
                    )
                    pa_load_btn = gr.Button("Load Experiment Metrics", scale=1)
                    pa_load_sample_btn = gr.Button("Fill Sample Data", scale=1)
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Variant A (Control) Metrics")
                        pa_a_imp = gr.Number(label="Variant A Impressions", value=0, precision=0)
                        pa_a_clk = gr.Number(label="Variant A Clicks", value=0, precision=0)
                        pa_a_conv = gr.Number(label="Variant A Conversions", value=0, precision=0)
                        pa_a_eng = gr.Number(label="Variant A Engagements", value=0, precision=0)
                        pa_a_sp = gr.Number(label="Variant A Spend ($)", value=0.0)
                        pa_a_rev = gr.Number(label="Variant A Revenue ($)", value=0.0)
                    with gr.Column():
                        gr.Markdown("#### Variant B (Challenger) Metrics")
                        pa_b_imp = gr.Number(label="Variant B Impressions", value=0, precision=0)
                        pa_b_clk = gr.Number(label="Variant B Clicks", value=0, precision=0)
                        pa_b_conv = gr.Number(label="Variant B Conversions", value=0, precision=0)
                        pa_b_eng = gr.Number(label="Variant B Engagements", value=0, precision=0)
                        pa_b_sp = gr.Number(label="Variant B Spend ($)", value=0.0)
                        pa_b_rev = gr.Number(label="Variant B Revenue ($)", value=0.0)
                pa_save_btn = gr.Button("Save Performance Metrics", variant="primary")
                pa_status = gr.Markdown("")
                pa_table = gr.Dataframe(
                    headers=["Metric", "Variant A (Control)", "Variant B (Challenger)"],
                    interactive=False,
                )
                with gr.Row():
                    pa_ctr_plot = gr.Plot()
                    pa_cvr_plot = gr.Plot()

            # 6. STATISTICAL ANALYSIS
            with gr.Tab("Statistical Analysis", id="tab_stats"):
                with gr.Row():
                    sa_exp = gr.Dropdown(
                        choices=init_choices,
                        value=init_choices[0] if init_choices else None,
                        label="Select Experiment",
                        scale=3,
                    )
                    sa_alpha = gr.Number(label="Significance Alpha", value=float(settings.get("significance_level", "0.05")))
                    sa_days = gr.Number(label="Observed Days", value=7, precision=0)
                    sa_run_btn = gr.Button("Run Statistical Test", variant="primary")
                    sa_sample_btn = gr.Button("Fill Sample Data")
                sa_report_md = gr.Markdown("Select an experiment and click **Run Statistical Test** (or click **Fill Sample Data**).")
                with gr.Row():
                    sa_save_res_btn = gr.Button("Save Result Snapshot")
                    sa_export_md_btn = gr.Button("Export Experiment Report (.md)")
                sa_dl_btn = gr.DownloadButton(label="Download Report", visible=False)
                sa_status = gr.Markdown("")

            # 7. EXPERIMENT HISTORY
            with gr.Tab("Experiment History", id="tab_history"):
                with gr.Row():
                    eh_search = gr.Textbox(label="Search", placeholder="Search name, objective, or platform...", scale=3)
                    eh_status_f = gr.Dropdown(choices=["All", "draft", "active", "paused", "completed"], value="All", label="Status")
                    eh_refresh_btn = gr.Button("Refresh")
                eh_df = gr.Dataframe(
                    headers=["ID", "Name", "Type", "Platform", "Status", "Origin", "CTR A", "CTR B", "Dates"],
                    value=_history_rows(),
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    eh_id = gr.Number(label="Experiment ID", precision=0, value=None)
                    eh_start_btn = gr.Button("Activate")
                    eh_pause_btn = gr.Button("Pause")
                    eh_complete_btn = gr.Button("Complete")
                    eh_delete_btn = gr.Button("Delete", variant="stop")
                eh_status_md = gr.Markdown("")

            # 8. CSV IMPORT / EXPORT
            with gr.Tab("CSV Import/Export", id="tab_csv"):
                gr.Markdown(
                    "### Import Daily Campaign Performance CSV\n"
                    "Required columns: `experiment_id, variant, date, impressions, clicks, conversions, spend, revenue` (optional: `engagements`)."
                )
                csv_file = gr.File(label="Upload CSV File", file_types=[".csv"])
                with gr.Row():
                    csv_import_btn = gr.Button("Validate & Import CSV", variant="primary")
                    csv_fill_sample_btn = gr.Button("Fill Sample Data")
                csv_status = gr.Markdown("")
                gr.Markdown("### Export Campaign Summaries")
                csv_export_btn = gr.Button("Generate All-Experiments Summary CSV")
                csv_dl_btn = gr.DownloadButton(label="Download Campaign Summaries CSV", visible=False)

            # 9. SETTINGS
            with gr.Tab("Settings", id="tab_settings"):
                with gr.Row():
                    set_model = gr.Dropdown(
                        choices=DEFAULT_TEXT_MODELS,
                        value=settings.get("gemini_model", "gemini-3.5-flash-lite"),
                        allow_custom_value=True,
                        label="Gemini Model",
                    )
                    set_alpha = gr.Number(label="Default Alpha", value=float(settings.get("significance_level", "0.05")))
                    set_power = gr.Number(label="Target Statistical Power", value=float(settings.get("statistical_power", "0.80")))
                    set_plat = gr.Dropdown(
                        choices=PLATFORMS,
                        value=settings.get("default_platform", "Meta Ads"),
                        allow_custom_value=True,
                        label="Default Platform",
                    )
                with gr.Row():
                    set_save_btn = gr.Button("Save Settings", variant="primary")
                    set_test_btn = gr.Button("Test Gemini API & Discover Models")
                set_status = gr.Markdown("")
                gr.Markdown(
                    f"### Database & Persistent Storage\n"
                    f"- **SQLite DB:** `{svc.db.db_path}`\n"
                    f"- **Storage Note:** {svc.db.storage_note}"
                )

        # ==================================================================
        # EVENT WIRING
        # ==================================================================
        def _refresh_dashboard():
            ctr_f, cvr_f = svc.analytics.build_ctr_cvr_comparison_chart()
            sp_f, tr_f = svc.analytics.build_spend_and_trend_charts()
            best = [
                [b["id"], b["name"], b["status"], b["conversions"], format_metric(b["ctr"], unit="%"), format_metric(b["roas"], unit="x")]
                for b in svc.analytics.get_portfolio_kpis()["best_experiments"]
            ]
            return _format_dashboard_kpis(svc), ctr_f, cvr_f, sp_f, tr_f, best

        dash_refresh_btn.click(
            _refresh_dashboard,
            outputs=[dash_kpis, dash_ctr_plot, dash_cvr_plot, dash_spend_plot, dash_trend_plot, dash_best_df],
        )
        dash_new_btn.click(lambda: gr.Tabs(selected="tab_create"), outputs=[main_tabs])

        def _load_sample_data():
            ids = svc.manager.load_sample_demo_data()
            kpis, c1, c2, s1, t1, best = _refresh_dashboard()
            d1, d2, d3 = _refresh_exp_dropdowns()
            return (
                f"Loaded synthetic sample experiments (IDs: {ids}). Clearly labelled `[SAMPLE DATA]`.",
                kpis,
                c1,
                c2,
                s1,
                t1,
                best,
                d1,
                d2,
                d3,
                _history_rows("All", ""),
            )

        dash_sample_btn.click(
            _load_sample_data,
            outputs=[dash_status, dash_kpis, dash_ctr_plot, dash_cvr_plot, dash_spend_plot, dash_trend_plot, dash_best_df, cc_exp, pa_exp, sa_exp, eh_df],
        )

        def _update_variant_previews(etype: str, a_txt: str, b_txt: str, a_img: str | None, b_img: str | None):
            is_img_cmp = etype == "Image advertisement comparison"
            hint = (
                "**Image Ad Mode Active:** Upload Variant A & B images below (or add text concepts) to compare them side by side."
                if is_img_cmp
                else "Tip: Select **Image advertisement comparison** to upload & preview image ads side by side."
            )
            a_img_note = " | _Image attached_" if a_img else ""
            b_img_note = " | _Image attached_" if b_img else ""
            prev_a = f"**Variant A (Control{a_img_note}):**\n\n{a_txt.strip() or '_Enter copy or upload an image above_'}"
            prev_b = f"**Variant B (Challenger{b_img_note}):**\n\n{b_txt.strip() or '_Enter copy or upload an image above_'}"
            return hint, prev_a, prev_b

        for trig in (ce_type.change, ce_a_text.change, ce_b_text.change, ce_a_img.change, ce_b_img.change):
            trig(
                _update_variant_previews,
                inputs=[ce_type, ce_a_text, ce_b_text, ce_a_img, ce_b_img],
                outputs=[ce_type_hint, ce_preview_a_md, ce_preview_b_md],
            )

        def _fill_sample_experiment():
            a_sample = "Automate Weekly Operations Reporting in Minutes — Start Your Free Trial"
            b_sample = "Cut Reporting Time by 60% — Try Free for 14 Days (No Credit Card Needed)"
            return (
                "Q4 SaaS Free-Trial Headline Test",
                "Marketing headline comparison",
                "Increase Free Trial Signups",
                "B2B Operations Managers & Team Leads",
                "LinkedIn Ads",
                "Testing clarity-led headline (Variant A) vs. quantified-savings + low-friction trial headline (Variant B).",
                "2026-12-01",
                "2026-12-15",
                a_sample,
                b_sample,
                f"**Variant A (Control):**\n\n{a_sample}",
                f"**Variant B (Challenger):**\n\n{b_sample}",
                "Sample experiment filled. Click **Create & Activate Experiment** to save it.",
            )

        ce_fill_sample_btn.click(
            _fill_sample_experiment,
            outputs=[
                ce_name,
                ce_type,
                ce_objective,
                ce_audience,
                ce_platform,
                ce_desc,
                ce_start,
                ce_end,
                ce_a_text,
                ce_b_text,
                ce_preview_a_md,
                ce_preview_b_md,
                ce_status,
            ],
        )

        def _create_exp(name, etype, obj, aud, plat, desc, sdate, edate, ca_txt, cb_txt, ca_img, cb_img, activate: bool):
            try:
                exp = svc.manager.create_experiment(
                    name=name,
                    experiment_type=etype,
                    objective=obj,
                    target_audience=aud,
                    description=desc,
                    platform=plat,
                    start_date=sdate,
                    end_date=edate,
                    creative_a_text=ca_txt,
                    creative_b_text=cb_txt,
                    creative_a_image=ca_img,
                    creative_b_image=cb_img,
                )
                if activate:
                    svc.db.set_experiment_status(exp["id"], "active")
                    status_lbl = "active"
                else:
                    status_lbl = "draft"
            except ValidationError as exc:
                return f"**Validation Error:** {exc}", gr.update(), gr.update(), gr.update(), gr.update()

            d1, d2, d3 = _refresh_exp_dropdowns()
            return (
                f"Created Experiment **#{exp['id']} — {exp['name']}** (`{status_lbl}`).",
                d1,
                d2,
                d3,
                _history_rows("All", ""),
            )

        ce_save_draft_btn.click(
            lambda *args: _create_exp(*args, False),
            inputs=[ce_name, ce_type, ce_objective, ce_audience, ce_platform, ce_desc, ce_start, ce_end, ce_a_text, ce_b_text, ce_a_img, ce_b_img],
            outputs=[ce_status, cc_exp, pa_exp, sa_exp, eh_df],
        )
        ce_save_active_btn.click(
            lambda *args: _create_exp(*args, True),
            inputs=[ce_name, ce_type, ce_objective, ce_audience, ce_platform, ce_desc, ce_start, ce_end, ce_a_text, ce_b_text, ce_a_img, ce_b_img],
            outputs=[ce_status, cc_exp, pa_exp, sa_exp, eh_df],
        )

        def _load_creatives_cmp(choice: str | None):
            eid = _parse_exp_choice(choice)
            if not eid or not (exp := svc.db.get_experiment(eid)):
                return "Select an experiment.", "Select an experiment.", None, None, ""
            va = exp["variants"]["A"]
            vb = exp["variants"]["B"]
            diff = compute_text_diff_summary(va["creative_text"], vb["creative_text"])
            img_a = va["image_path"] if va["image_path"] and os.path.exists(va["image_path"]) else None
            img_b = vb["image_path"] if vb["image_path"] and os.path.exists(vb["image_path"]) else None
            return (
                f"### Variant A (Control)\n{va['creative_text'] or '_Image only_'}",
                f"### Variant B (Challenger)\n{vb['creative_text'] or '_Image only_'}",
                img_a,
                img_b,
                f"**Detected Text Differences:** {diff}",
            )

        cc_load_btn.click(
            _load_creatives_cmp,
            inputs=[cc_exp],
            outputs=[cc_a_md, cc_b_md, cc_a_img, cc_b_img, cc_diff_md],
        )

        def _run_qual_review(choice: str | None):
            eid = _parse_exp_choice(choice)
            if not eid or not (exp := svc.db.get_experiment(eid)):
                return "Select an experiment first."
            try:
                res = svc.marketing_gen.evaluate_creatives_qualitative(
                    creative_a=exp["variants"]["A"]["creative_text"],
                    creative_b=exp["variants"]["B"]["creative_text"],
                    objective=exp["objective"],
                    target_audience=exp["target_audience"],
                    platform=exp["platform"],
                )
            except (ValueError, GeminiAPIError) as exc:
                return f"**Gemini Review Error:** {exc}"
            return (
                f"### Qualitative Creative Feedback\n"
                f"- **Clarity:** {res.get('clarity', '—')}\n"
                f"- **Messaging:** {res.get('messaging', '—')}\n"
                f"- **Audience Relevance:** {res.get('audience_relevance', '—')}\n"
                f"- **Brand Consistency:** {res.get('brand_consistency', '—')}\n"
                f"- **Summary:** {res.get('summary', '—')}\n\n"
                f"*{res['disclaimer']}*"
            )

        cc_qual_btn.click(_run_qual_review, inputs=[cc_exp], outputs=[cc_qual_md])

        def _gen_marketing_copy(brief, ctype, obj, aud, plat, tone):
            try:
                res = svc.marketing_gen.generate_ab_variations(
                    product_or_offer=brief,
                    copy_type=ctype,
                    objective=obj,
                    target_audience=aud,
                    platform=plat,
                    brand_tone=tone,
                )
            except (ValueError, GeminiAPIError) as exc:
                return f"**Error:** {exc}", "", "", ""
            fb = res.get("qualitative_feedback", {})
            fb_md = (
                f"**Differences:** {res['diff_summary']}\n\n"
                f"**Qualitative Notes:** Clarity: {fb.get('clarity', '—')} | Messaging: {fb.get('messaging', '—')} | "
                f"Audience: {fb.get('audience_relevance', '—')} | Brand: {fb.get('brand_consistency', '—')}\n\n"
                f"*{res['disclaimer']}*"
            )
            return f"Generated A/B variations via `{res['model_name']}`.", res["creative_a"], res["creative_b"], fb_md

        mg_gen_btn.click(
            _gen_marketing_copy,
            inputs=[mg_brief, mg_type, mg_obj, mg_aud, mg_plat, mg_tone],
            outputs=[mg_status, mg_out_a, mg_out_b, mg_feedback_md],
        )
        mg_fill_sample_btn.click(
            lambda: (
                "AI workflow automation tool that saves B2B operations teams 5 hours per week on client reporting",
                "Marketing headlines",
                "Increase Free Trial Signups",
                "B2B Operations Managers & Team Leads",
                "LinkedIn Ads",
                "Clear, confident, ROI-focused",
                "Sample marketing brief loaded.",
            ),
            outputs=[mg_brief, mg_type, mg_obj, mg_aud, mg_plat, mg_tone, mg_status],
        )
        def _send_generated_to_create(a_txt: str, b_txt: str, obj: str, aud: str, plat: str):
            a_clean = (a_txt or "").strip()
            b_clean = (b_txt or "").strip()
            if not a_clean or not b_clean:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    "**Missing Variants:** Generate or enter both Variant A and Variant B before sending to Create Experiment.",
                )
            return (
                a_clean,
                b_clean,
                obj,
                aud,
                plat,
                f"**Variant A (Control):**\n\n{a_clean}",
                f"**Variant B (Challenger):**\n\n{b_clean}",
                gr.Tabs(selected="tab_create"),
                "Loaded Variant A & B into Create Experiment.",
            )

        mg_send_btn.click(
            _send_generated_to_create,
            inputs=[mg_out_a, mg_out_b, mg_obj, mg_aud, mg_plat],
            outputs=[ce_a_text, ce_b_text, ce_objective, ce_audience, ce_platform, ce_preview_a_md, ce_preview_b_md, main_tabs, mg_status],
        )

        def _metrics_table(exp: dict[str, Any]):
            ma = calculate_metrics(exp["metrics"]["A"])
            mb = calculate_metrics(exp["metrics"]["B"])
            return [
                ["Impressions", f"{ma['impressions']:,}", f"{mb['impressions']:,}"],
                ["Clicks", f"{ma['clicks']:,}", f"{mb['clicks']:,}"],
                ["Conversions", f"{ma['conversions']:,}", f"{mb['conversions']:,}"],
                ["Engagements", f"{ma['engagements']:,}", f"{mb['engagements']:,}"],
                ["Spend", format_metric(ma["spend"], unit="$"), format_metric(mb["spend"], unit="$")],
                ["Revenue", format_metric(ma["revenue"], unit="$"), format_metric(mb["revenue"], unit="$")],
                ["CTR", format_metric(ma["ctr"], unit="%"), format_metric(mb["ctr"], unit="%")],
                ["Conversion Rate", format_metric(ma["conversion_rate"], unit="%"), format_metric(mb["conversion_rate"], unit="%")],
                ["CPC", format_metric(ma["cpc"], unit="$"), format_metric(mb["cpc"], unit="$")],
                ["CPA", format_metric(ma["cpa"], unit="$"), format_metric(mb["cpa"], unit="$")],
                ["ROAS", format_metric(ma["roas"], unit="x"), format_metric(mb["roas"], unit="x")],
            ]

        def _load_perf_metrics(choice: str | None):
            eid = _parse_exp_choice(choice)
            if not eid or not (exp := svc.db.get_experiment(eid)):
                return (0,) * 12 + ("Select an experiment.", [], None, None)
            ma = exp["metrics"]["A"]
            mb = exp["metrics"]["B"]
            c1, c2 = svc.analytics.build_ctr_cvr_comparison_chart(exp)
            return (
                ma["impressions"], ma["clicks"], ma["conversions"], ma["engagements"], ma["spend"], ma["revenue"],
                mb["impressions"], mb["clicks"], mb["conversions"], mb["engagements"], mb["spend"], mb["revenue"],
                f"Loaded metrics for **#{eid} — {exp['name']}**.",
                _metrics_table(exp),
                c1,
                c2,
            )

        pa_load_btn.click(
            _load_perf_metrics,
            inputs=[pa_exp],
            outputs=[
                pa_a_imp, pa_a_clk, pa_a_conv, pa_a_eng, pa_a_sp, pa_a_rev,
                pa_b_imp, pa_b_clk, pa_b_conv, pa_b_eng, pa_b_sp, pa_b_rev,
                pa_status, pa_table, pa_ctr_plot, pa_cvr_plot,
            ],
        )

        def _save_perf_metrics(choice, ai, ac, acv, ae, asp, arev, bi, bc, bcv, be, bsp, brev):
            eid = _parse_exp_choice(choice)
            if not eid:
                return "**Missing Experiment:** Select (or create) an experiment before saving campaign numbers.", [], None, None
            try:
                try:
                    svc.manager.update_variant_metrics(experiment_id=eid, variant_label="A", impressions=ai, clicks=ac, conversions=acv, engagements=ae, spend=asp, revenue=arev)
                except (ValidationError, ValueError) as exc:
                    raise ValidationError(f"Variant A (Control): {exc}") from exc
                try:
                    svc.manager.update_variant_metrics(experiment_id=eid, variant_label="B", impressions=bi, clicks=bc, conversions=bcv, engagements=be, spend=bsp, revenue=brev)
                except (ValidationError, ValueError) as exc:
                    raise ValidationError(f"Variant B (Challenger): {exc}") from exc
            except (ValidationError, ValueError) as exc:
                return f"**Metric Validation Error:** {exc}", gr.update(), gr.update(), gr.update()
            exp = svc.db.get_experiment(eid)
            c1, c2 = svc.analytics.build_ctr_cvr_comparison_chart(exp)
            return f"Saved metrics for Experiment #{eid}.", _metrics_table(exp), c1, c2

        pa_save_btn.click(
            _save_perf_metrics,
            inputs=[pa_exp, pa_a_imp, pa_a_clk, pa_a_conv, pa_a_eng, pa_a_sp, pa_a_rev, pa_b_imp, pa_b_clk, pa_b_conv, pa_b_eng, pa_b_sp, pa_b_rev],
            outputs=[pa_status, pa_table, pa_ctr_plot, pa_cvr_plot],
        )

        def _load_sample_perf_numbers(choice: str | None):
            eid = _parse_exp_choice(choice)
            if not eid or not svc.db.get_experiment(eid):
                ids = svc.manager.load_sample_demo_data()
                eid = ids[0]
            svc.manager.update_variant_metrics(experiment_id=eid, variant_label="A", impressions=4000, clicks=120, conversions=14, engagements=180, spend=390.0, revenue=1680.0)
            svc.manager.update_variant_metrics(experiment_id=eid, variant_label="B", impressions=4000, clicks=184, conversions=32, engagements=260, spend=390.0, revenue=3840.0)
            exp = svc.db.get_experiment(eid)
            c1, c2 = svc.analytics.build_ctr_cvr_comparison_chart(exp)
            d1, d2, d3 = _refresh_exp_dropdowns()
            return (
                4000, 120, 14, 180, 390.0, 1680.0,
                4000, 184, 32, 260, 390.0, 3840.0,
                f"Loaded & saved sample campaign numbers for **#{eid} — {exp['name']}**.",
                _metrics_table(exp),
                c1,
                c2,
                d1,
                d2,
                d3,
            )

        pa_load_sample_btn.click(
            _load_sample_perf_numbers,
            inputs=[pa_exp],
            outputs=[
                pa_a_imp, pa_a_clk, pa_a_conv, pa_a_eng, pa_a_sp, pa_a_rev,
                pa_b_imp, pa_b_clk, pa_b_conv, pa_b_eng, pa_b_sp, pa_b_rev,
                pa_status, pa_table, pa_ctr_plot, pa_cvr_plot, cc_exp, pa_exp, sa_exp,
            ],
        )

        def _format_stats_report(res: dict[str, Any]) -> str:
            ctr = res["ctr_test"]
            cvr = res["cvr_test"]
            warns = [*ctr.get("warnings", []), *cvr.get("warnings", [])]
            warn_md = "\n".join(f"- ⚠️ {w}" for w in dict.fromkeys(warns)) if warns else "- Sample checks look adequate."
            return (
                f"### Verdict: **{res['verdict']}**\n"
                f"{res['rationale']}\n\n"
                f"#### CTR Two-Proportion Test\n"
                f"- Creative A CTR: `{ctr.get('rate_a')}%` | Creative B CTR: `{ctr.get('rate_b')}%`\n"
                f"- Difference (B - A): `{ctr.get('diff_b_minus_a')} pp` | 95% CI: `[{ctr.get('ci_low')}, {ctr.get('ci_high')}] pp`\n"
                f"- p-value: `{ctr.get('p_value')}` | Approx. MDE (80% power): `{ctr.get('mde_pct_points')} pp`\n\n"
                f"#### Conversion Rate Two-Proportion Test\n"
                f"- Creative A CVR: `{cvr.get('rate_a')}%` | Creative B CVR: `{cvr.get('rate_b')}%`\n"
                f"- Difference (B - A): `{cvr.get('diff_b_minus_a')} pp` | 95% CI: `[{cvr.get('ci_low')}, {cvr.get('ci_high')}] pp`\n"
                f"- p-value: `{cvr.get('p_value')}` | Approx. MDE (80% power): `{cvr.get('mde_pct_points')} pp`\n\n"
                f"#### Sample Size & Duration Guidance\n"
                f"- Recommended Impressions per Variant (for 20% relative CTR lift): `{ctr.get('recommended_per_variant')}`\n"
                f"- Estimated Additional Days Needed: `{res['estimated_additional_days']}` day(s)\n"
                f"{warn_md}\n\n"
                f"*{res['assumptions']}*"
            )

        def _run_stats(choice: str | None, alpha: float, days: int):
            eid = _parse_exp_choice(choice)
            if not eid or not (exp := svc.db.get_experiment(eid)):
                return "**Missing Experiment:** Select an experiment first (or click **Load Sample Campaign Numbers**)."
            res = svc.stats.analyze_experiment(exp, alpha=float(alpha), observed_days=int(days))
            return _format_stats_report(res)

        sa_run_btn.click(_run_stats, inputs=[sa_exp, sa_alpha, sa_days], outputs=[sa_report_md])

        def _load_sample_and_run_stats(choice: str | None, alpha: float, days: int):
            eid = _parse_exp_choice(choice)
            if not eid or not svc.db.get_experiment(eid):
                ids = svc.manager.load_sample_demo_data()
                eid = ids[0]
            svc.manager.update_variant_metrics(experiment_id=eid, variant_label="A", impressions=4000, clicks=120, conversions=14, engagements=180, spend=390.0, revenue=1680.0)
            svc.manager.update_variant_metrics(experiment_id=eid, variant_label="B", impressions=4000, clicks=184, conversions=32, engagements=260, spend=390.0, revenue=3840.0)
            exp = svc.db.get_experiment(eid)
            res = svc.stats.analyze_experiment(exp, alpha=float(alpha), observed_days=int(days))
            d1, d2, d3 = _refresh_exp_dropdowns()
            return _format_stats_report(res), d1, d2, d3, f"Loaded sample campaign numbers for **#{eid} — {exp['name']}**."

        sa_sample_btn.click(
            _load_sample_and_run_stats,
            inputs=[sa_exp, sa_alpha, sa_days],
            outputs=[sa_report_md, cc_exp, pa_exp, sa_exp, sa_status],
        )

        def _save_stats_snapshot(choice: str | None, alpha: float, days: int):
            eid = _parse_exp_choice(choice)
            if not eid or not (exp := svc.db.get_experiment(eid)):
                return "Select an experiment first."
            res = svc.stats.analyze_experiment(exp, alpha=float(alpha), observed_days=int(days))
            rid = svc.db.save_experiment_result(
                experiment_id=eid,
                verdict=res["verdict"],
                ctr_diff=res["ctr_test"].get("diff_b_minus_a"),
                cvr_diff=res["cvr_test"].get("diff_b_minus_a"),
                ctr_p_value=res["ctr_test"].get("p_value"),
                cvr_p_value=res["cvr_test"].get("p_value"),
                summary=res,
            )
            return f"Saved statistical snapshot **#{rid}** for Experiment #{eid} (`{res['verdict']}`)."

        sa_save_res_btn.click(_save_stats_snapshot, inputs=[sa_exp, sa_alpha, sa_days], outputs=[sa_status])

        def _export_md_report(choice: str | None, alpha: float, days: int):
            eid = _parse_exp_choice(choice)
            if not eid or not (exp := svc.db.get_experiment(eid)):
                return gr.DownloadButton(visible=False), "Select an experiment first."
            res = svc.stats.analyze_experiment(exp, alpha=float(alpha), observed_days=int(days))
            path = svc.reports.export_experiment_report_markdown(exp, res)
            return gr.DownloadButton(label=f"Download Experiment #{eid} Report", value=path, visible=True), f"Generated `{path}`."

        sa_export_md_btn.click(_export_md_report, inputs=[sa_exp, sa_alpha, sa_days], outputs=[sa_dl_btn, sa_status])

        # History events
        for trig in (eh_refresh_btn.click, eh_search.change, eh_status_f.change):
            trig(_history_rows, inputs=[eh_status_f, eh_search], outputs=[eh_df])

        def _select_eh_row(tbl, evt: gr.SelectData):
            try:
                idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                return int(tbl.iloc[idx, 0]) if hasattr(tbl, "iloc") else int(tbl[idx][0])
            except Exception:
                return None

        eh_df.select(_select_eh_row, inputs=[eh_df], outputs=[eh_id])

        def _change_status(eid_val, new_st, f_st, f_q):
            if not eid_val:
                return gr.update(), "Select an experiment ID.", gr.update(), gr.update(), gr.update()
            svc.db.set_experiment_status(int(eid_val), new_st)
            d1, d2, d3 = _refresh_exp_dropdowns()
            return _history_rows(f_st, f_q), f"Experiment #{int(eid_val)} -> `{new_st}`.", d1, d2, d3

        eh_start_btn.click(lambda i, s, q: _change_status(i, "active", s, q), inputs=[eh_id, eh_status_f, eh_search], outputs=[eh_df, eh_status_md, cc_exp, pa_exp, sa_exp])
        eh_pause_btn.click(lambda i, s, q: _change_status(i, "paused", s, q), inputs=[eh_id, eh_status_f, eh_search], outputs=[eh_df, eh_status_md, cc_exp, pa_exp, sa_exp])
        eh_complete_btn.click(lambda i, s, q: _change_status(i, "completed", s, q), inputs=[eh_id, eh_status_f, eh_search], outputs=[eh_df, eh_status_md, cc_exp, pa_exp, sa_exp])

        def _delete_exp(eid_val, f_st, f_q):
            if not eid_val:
                return gr.update(), "Select an experiment ID.", gr.update(), gr.update(), gr.update()
            svc.db.delete_experiment(int(eid_val))
            d1, d2, d3 = _refresh_exp_dropdowns()
            return _history_rows(f_st, f_q), f"Deleted Experiment #{int(eid_val)}.", d1, d2, d3

        eh_delete_btn.click(_delete_exp, inputs=[eh_id, eh_status_f, eh_search], outputs=[eh_df, eh_status_md, cc_exp, pa_exp, sa_exp])

        # CSV Import/Export
        def _import_csv(file_obj):
            if not file_obj:
                return "Upload a CSV file first.", gr.update()
            path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
            try:
                rows = parse_and_validate_csv(path)
            except ValidationError as exc:
                return f"**CSV Rejected:** {exc}", gr.update()

            affected_ids: set[int] = set()
            for r in rows:
                exp = svc.db.get_experiment(r["experiment_id"])
                if not exp:
                    return f"**CSV Rejected:** Experiment ID `{r['experiment_id']}` does not exist.", gr.update()
                svc.db.upsert_daily_performance(
                    experiment_id=r["experiment_id"],
                    variant_label=r["variant"],
                    perf_date=r["date"],
                    impressions=r["impressions"],
                    clicks=r["clicks"],
                    conversions=r["conversions"],
                    engagements=r["engagements"],
                    spend=r["spend"],
                    revenue=r["revenue"],
                )
                affected_ids.add(r["experiment_id"])
            for eid in affected_ids:
                svc.db.sync_campaign_totals_from_daily(eid)
            return f"Imported **{len(rows)}** validated row(s) across {len(affected_ids)} experiment(s).", _history_rows("All", "")

        csv_import_btn.click(_import_csv, inputs=[csv_file], outputs=[csv_status, eh_df])

        def _fill_sample_csv():
            exps = svc.db.list_experiments()
            if not exps:
                ids = svc.manager.load_sample_demo_data()
                eid = ids[0]
            else:
                eid = exps[0]["id"]
            sample_path = svc.db.exports_dir / "sample_daily_metrics.csv"
            sample_path.write_text(
                "experiment_id,variant,date,impressions,clicks,conversions,spend,revenue\n"
                f"{eid},A,2026-12-01,1500,45,6,140.00,660.00\n"
                f"{eid},B,2026-12-01,1500,68,12,140.00,1320.00\n",
                encoding="utf-8",
            )
            return str(sample_path), f"Sample CSV loaded for Experiment #{eid}. Click **Validate & Import CSV**."

        csv_fill_sample_btn.click(_fill_sample_csv, outputs=[csv_file, csv_status])

        def _export_csv_summaries():
            path = svc.reports.export_all_summaries_csv()
            return gr.DownloadButton(label="Download Campaign Summaries CSV", value=path, visible=True), f"Exported `{path}`."

        csv_export_btn.click(_export_csv_summaries, outputs=[csv_dl_btn, csv_status])

        # Settings
        set_save_btn.click(
            lambda m, a, p, pl: (
                svc.db.update_settings({"gemini_model": m.strip(), "significance_level": a, "statistical_power": p, "default_platform": pl}),
                f"Settings saved. Active model: `{m.strip()}`.",
            )[1],
            inputs=[set_model, set_alpha, set_power, set_plat],
            outputs=[set_status],
        )

        def _test_api():
            try:
                res = svc.gemini.test_connection()
                return res["message"], gr.Dropdown(choices=sorted(set([*DEFAULT_TEXT_MODELS, *res["models"]])))
            except GeminiAPIError as exc:
                return f"**API Check Failed:** {exc}", gr.update()

        set_test_btn.click(_test_api, outputs=[set_status, set_model])

    return demo, svc


def launch_app() -> None:
    demo, _ = create_app()
    launch_kwargs: dict[str, Any] = {
        "server_name": os.getenv("GRADIO_SERVER_NAME") or "0.0.0.0",
        "server_port": int(os.getenv("GRADIO_SERVER_PORT") or "7860"),
    }
    if "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    launch_app()
