"""Tests for Gradio application startup (when gradio & plotly are installed)."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_app_startup(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    pytest.importorskip("plotly")
    pytest.importorskip("pandas")

    from app import MarketingPlatformServices, create_app

    svc = MarketingPlatformServices(db_path=str(tmp_path / "ab.db"), storage_dir=str(tmp_path))
    demo, _ = create_app(svc)
    assert demo is not None
