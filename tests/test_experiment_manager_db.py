"""Tests for ExperimentManager, SQLite DB operations, sample data, and report generation."""

from __future__ import annotations

from pathlib import Path

from database.db import DatabaseManager
from modules.experiment_manager import ExperimentManager
from modules.report_generator import ReportGeneratorModule
from modules.statistical_analysis import StatisticalAnalysisModule


def test_experiment_lifecycle_and_reports(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "ab.db", storage_dir=tmp_path)
    mgr = ExperimentManager(db)

    exp = mgr.create_experiment(
        name="Landing Hero Test",
        experiment_type="Landing-page copy comparison",
        objective="Signups",
        target_audience="Developers",
        description="Testing CTA clarity",
        platform="Web Landing Page",
        start_date="2026-11-01",
        end_date="2026-11-10",
        creative_a_text="Start Coding Free",
        creative_b_text="Deploy Your API in 60 Seconds",
    )
    eid = exp["id"]
    assert db.set_experiment_status(eid, "active") is True

    mgr.update_variant_metrics(
        experiment_id=eid, variant_label="A", impressions=2000, clicks=100, conversions=10, engagements=150, spend=100.0, revenue=300.0
    )
    mgr.update_variant_metrics(
        experiment_id=eid, variant_label="B", impressions=2000, clicks=160, conversions=24, engagements=220, spend=100.0, revenue=720.0
    )

    loaded = db.get_experiment(eid)
    assert loaded is not None
    assert loaded["metrics"]["B"]["conversions"] == 24

    stats = StatisticalAnalysisModule().analyze_experiment(loaded)
    reports = ReportGeneratorModule(db)
    md_path = reports.export_experiment_report_markdown(loaded, stats)
    csv_path = reports.export_all_summaries_csv()
    assert Path(md_path).exists()
    assert Path(csv_path).exists()

    sample_ids = mgr.load_sample_demo_data()
    assert len(sample_ids) == 2
    assert all(db.get_experiment(sid)["is_sample"] for sid in sample_ids)

    assert db.delete_experiment(eid) is True
    assert db.get_experiment(eid) is None
