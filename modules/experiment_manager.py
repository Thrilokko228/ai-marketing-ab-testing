"""Experiment lifecycle management, image creative storage, and clearly labelled sample data."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from database.db import DatabaseManager
from utils.validators import validate_experiment_inputs, validate_metrics_values

EXPERIMENT_TYPES: list[str] = [
    "Image advertisement comparison",
    "Marketing headline comparison",
    "Promotional copy comparison",
    "Social media post comparison",
    "Product description comparison",
    "Call-to-action comparison",
    "Landing-page copy comparison",
]

PLATFORMS: list[str] = [
    "Meta Ads",
    "Google Ads",
    "LinkedIn Ads",
    "Instagram",
    "TikTok",
    "Email Campaign",
    "Web Landing Page",
]


class ExperimentManager:
    """Handles A/B experiment CRUD, status transitions, metrics updates, and demo data."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def _persist_uploaded_image(self, src_path: str | None) -> str:
        if not src_path:
            return ""
        src = Path(src_path)
        if not src.exists():
            return ""
        dest = self.db.uploads_dir / f"creative_{uuid.uuid4().hex[:10]}{src.suffix.lower() or '.png'}"
        shutil.copy2(src, dest)
        return str(dest)

    def create_experiment(
        self,
        *,
        name: str,
        experiment_type: str,
        objective: str,
        target_audience: str,
        description: str,
        platform: str,
        start_date: str,
        end_date: str,
        creative_a_text: str,
        creative_b_text: str,
        creative_a_image: str | None = None,
        creative_b_image: str | None = None,
    ) -> dict[str, Any]:
        img_a = self._persist_uploaded_image(creative_a_image)
        img_b = self._persist_uploaded_image(creative_b_image)
        validated = validate_experiment_inputs(
            name=name,
            experiment_type=experiment_type,
            objective=objective,
            target_audience=target_audience,
            platform=platform,
            start_date=start_date,
            end_date=end_date,
            creative_a_text=creative_a_text,
            creative_b_text=creative_b_text,
            creative_a_image=img_a,
            creative_b_image=img_b,
        )
        exp_id = self.db.create_experiment(
            **validated,
            description=description.strip(),
            creative_a_text=creative_a_text.strip(),
            creative_b_text=creative_b_text.strip(),
            creative_a_image=img_a,
            creative_b_image=img_b,
            status="draft",
            is_sample=False,
        )
        return self.db.get_experiment(exp_id) or {}

    def update_experiment(
        self,
        experiment_id: int,
        *,
        name: str,
        experiment_type: str,
        objective: str,
        target_audience: str,
        description: str,
        platform: str,
        start_date: str,
        end_date: str,
        creative_a_text: str,
        creative_b_text: str,
        creative_a_image: str | None = None,
        creative_b_image: str | None = None,
    ) -> dict[str, Any]:
        existing = self.db.get_experiment(experiment_id)
        if not existing:
            raise ValueError(f"Experiment #{experiment_id} not found.")
        img_a = self._persist_uploaded_image(creative_a_image) if creative_a_image else existing["variants"]["A"]["image_path"]
        img_b = self._persist_uploaded_image(creative_b_image) if creative_b_image else existing["variants"]["B"]["image_path"]
        validated = validate_experiment_inputs(
            name=name,
            experiment_type=experiment_type,
            objective=objective,
            target_audience=target_audience,
            platform=platform,
            start_date=start_date,
            end_date=end_date,
            creative_a_text=creative_a_text,
            creative_b_text=creative_b_text,
            creative_a_image=img_a,
            creative_b_image=img_b,
        )
        self.db.update_experiment(
            experiment_id,
            **validated,
            description=description.strip(),
            creative_a_text=creative_a_text.strip(),
            creative_b_text=creative_b_text.strip(),
            creative_a_image=img_a,
            creative_b_image=img_b,
        )
        return self.db.get_experiment(experiment_id) or {}

    def update_variant_metrics(
        self,
        *,
        experiment_id: int,
        variant_label: str,
        impressions: int,
        clicks: int,
        conversions: int,
        engagements: int,
        spend: float,
        revenue: float,
    ) -> None:
        if variant_label not in ("A", "B"):
            raise ValueError("Variant must be 'A' or 'B'.")
        clean = validate_metrics_values(
            impressions=impressions,
            clicks=clicks,
            conversions=conversions,
            engagements=engagements,
            spend=spend,
            revenue=revenue,
        )
        self.db.upsert_campaign_metrics(
            experiment_id=experiment_id,
            variant_label=variant_label,
            **clean,
        )

    def load_sample_demo_data(self) -> list[int]:
        """Insert clearly labelled synthetic sample experiments for exploration."""
        existing = [e for e in self.db.list_experiments() if e.get("is_sample")]
        if existing:
            return [e["id"] for e in existing]

        samples = [
            {
                "name": "[SAMPLE DATA] SaaS Trial Headline Test",
                "experiment_type": "Marketing headline comparison",
                "objective": "Increase Free Trial Signups",
                "target_audience": "B2B Operations Managers",
                "description": "Synthetic sample experiment comparing benefit-led vs. speed-led headlines.",
                "platform": "LinkedIn Ads",
                "start_date": "2026-11-01",
                "end_date": "2026-11-14",
                "status": "completed",
                "a_text": "Automate Weekly Operations Reporting in Minutes",
                "b_text": "Cut Reporting Time by 60% — Start Free Trial",
                "daily": [
                    ("2026-11-01", (1200, 36, 4, 52, 120.0, 480.0), (1200, 54, 9, 78, 120.0, 1080.0)),
                    ("2026-11-02", (1300, 40, 5, 60, 130.0, 600.0), (1300, 62, 11, 88, 130.0, 1320.0)),
                    ("2026-11-03", (1400, 44, 5, 65, 140.0, 600.0), (1400, 68, 12, 95, 140.0, 1440.0)),
                ],
            },
            {
                "name": "[SAMPLE DATA] Eco Bottle CTA Button Test",
                "experiment_type": "Call-to-action comparison",
                "objective": "E-commerce Purchases",
                "target_audience": "Eco-conscious runners",
                "description": "Synthetic sample experiment currently collecting early traffic.",
                "platform": "Meta Ads",
                "start_date": "2026-11-20",
                "end_date": "2026-12-10",
                "status": "active",
                "a_text": "Shop Sustainable Hydration",
                "b_text": "Claim 15% Off Your First Bottle",
                "daily": [
                    ("2026-11-20", (420, 14, 2, 22, 45.0, 110.0), (430, 16, 2, 25, 45.0, 115.0)),
                ],
            },
        ]

        created_ids: list[int] = []
        for s in samples:
            eid = self.db.create_experiment(
                name=s["name"],
                experiment_type=s["experiment_type"],
                objective=s["objective"],
                target_audience=s["target_audience"],
                description=s["description"],
                platform=s["platform"],
                start_date=s["start_date"],
                end_date=s["end_date"],
                creative_a_text=s["a_text"],
                creative_b_text=s["b_text"],
                status=s["status"],
                is_sample=True,
            )
            for dt, a_vals, b_vals in s["daily"]:
                self.db.upsert_daily_performance(
                    experiment_id=eid, variant_label="A", perf_date=dt,
                    impressions=a_vals[0], clicks=a_vals[1], conversions=a_vals[2],
                    engagements=a_vals[3], spend=a_vals[4], revenue=a_vals[5],
                )
                self.db.upsert_daily_performance(
                    experiment_id=eid, variant_label="B", perf_date=dt,
                    impressions=b_vals[0], clicks=b_vals[1], conversions=b_vals[2],
                    engagements=b_vals[3], spend=b_vals[4], revenue=b_vals[5],
                )
            self.db.sync_campaign_totals_from_daily(eid)
            created_ids.append(eid)
        return created_ids
