"""Tests for Gemini marketing copy generation, qualitative evaluation, and error handling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db import DatabaseManager
from modules.marketing_generator import MarketingGeneratorModule
from services.gemini_client import GeminiAPIError, GeminiClientService


def test_gemini_client_errors_and_marketing_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiClientService(api_key="")
    with pytest.raises(GeminiAPIError, match="GEMINI_API_KEY"):
        client._get_api_key()

    db = DatabaseManager(db_path=tmp_path / "ab.db", storage_dir=tmp_path)
    valid_client = GeminiClientService(api_key="test-key")
    fake_models = SimpleNamespace(
        generate_content=lambda **kw: SimpleNamespace(
            text='{"creative_a": "Save 20% Today", "creative_b": "Unlock Faster Workflows Now", "key_differences": ["Discount vs speed"], "qualitative_feedback": {"clarity": "High", "messaging": "Direct", "audience_relevance": "Strong", "brand_consistency": "Consistent"}}'
        )
    )
    monkeypatch.setattr(
        valid_client,
        "_create_client",
        lambda: (SimpleNamespace(models=fake_models), SimpleNamespace(GenerateContentConfig=lambda **kw: kw)),
    )

    gen = MarketingGeneratorModule(db, valid_client)
    res = gen.generate_ab_variations(
        product_or_offer="AI Analytics Suite",
        copy_type="Marketing headlines",
        objective="Demo bookings",
        target_audience="VP Marketing",
        platform="LinkedIn Ads",
    )
    assert res["creative_a"] == "Save 20% Today"
    assert "Replaced" in res["diff_summary"]
    assert "NOT be treated as actual campaign performance" in res["disclaimer"]
    assert len(db.list_generated_copy()) == 1
