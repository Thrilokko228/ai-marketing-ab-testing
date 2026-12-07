"""Gemini-powered Marketing Copy Generator and Qualitative Creative Evaluator."""

from __future__ import annotations

import difflib
from typing import Any

from database.db import DatabaseManager
from services.gemini_client import GeminiClientService

COPY_TYPES: list[str] = [
    "Marketing headlines",
    "Promotional captions",
    "Advertisement descriptions",
    "Call-to-action variations",
    "Product promotion copy",
    "Alternative campaign messages",
]


def compute_text_diff_summary(text_a: str, text_b: str) -> str:
    """Produce a clear line/word difference summary between Creative A and Creative B."""
    words_a = text_a.strip().split()
    words_b = text_b.strip().split()
    matcher = difflib.SequenceMatcher(None, words_a, words_b)
    changes: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            changes.append(f"Replaced '{' '.join(words_a[i1:i2])}' -> '{' '.join(words_b[j1:j2])}'")
        elif tag == "delete":
            changes.append(f"Removed '{' '.join(words_a[i1:i2])}'")
        elif tag == "insert":
            changes.append(f"Added '{' '.join(words_b[j1:j2])}'")
    return " | ".join(changes) if changes else "Creative A and Creative B are identical."


class MarketingGeneratorModule:
    """Uses Gemini to generate A/B copy variations and qualitative feedback."""

    DISCLAIMER = (
        "AI Disclaimer: Qualitative feedback reflects language/messaging heuristics only and "
        "must NOT be treated as actual campaign performance or a prediction of statistical results."
    )

    def __init__(self, db: DatabaseManager, gemini: GeminiClientService) -> None:
        self.db = db
        self.gemini = gemini

    def generate_ab_variations(
        self,
        *,
        product_or_offer: str,
        copy_type: str,
        objective: str,
        target_audience: str,
        platform: str,
        brand_tone: str = "Clear and trustworthy",
        experiment_id: int | None = None,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        if not product_or_offer.strip():
            raise ValueError("Please describe your product, offer, or campaign brief.")

        chosen_model = model_name or self.db.get_setting("gemini_model", "gemini-3.5-flash-lite")
        system_instruction = (
            "You are a Senior Performance Marketing Copywriter. Generate two distinct A/B test variations "
            "(Creative A: control/clarity-first angle; Creative B: contrasting value-proposition or urgency angle). "
            "Return ONLY a valid JSON object with keys:\n"
            "- creative_a: string\n"
            "- creative_b: string\n"
            "- key_differences: list of strings explaining how A and B test different hypotheses\n"
            "- qualitative_feedback: object with keys 'clarity', 'messaging', 'audience_relevance', 'brand_consistency'"
        )
        user_prompt = (
            f"Copy Type: {copy_type}\n"
            f"Campaign Objective: {objective}\n"
            f"Target Audience: {target_audience}\n"
            f"Platform: {platform}\n"
            f"Brand Tone: {brand_tone}\n"
            f"Product/Offer Brief: {product_or_offer.strip()}"
        )

        raw = self.gemini.generate_structured_json(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            model_name=chosen_model,
            temperature=0.6,
        )
        creative_a = str(raw.get("creative_a", "")).strip()
        creative_b = str(raw.get("creative_b", "")).strip()
        if not creative_a or not creative_b:
            raise ValueError("Gemini did not return both creative_a and creative_b.")

        diff_summary = compute_text_diff_summary(creative_a, creative_b)
        feedback = raw.get("qualitative_feedback") if isinstance(raw.get("qualitative_feedback"), dict) else {}
        used_model = str(raw.get("_model_used", chosen_model))

        self.db.save_generated_copy(
            experiment_id=experiment_id,
            copy_type=copy_type,
            platform=platform,
            audience=target_audience,
            creative_a=creative_a,
            creative_b=creative_b,
            diff_summary=diff_summary,
            qualitative_feedback=feedback,
            model_name=used_model,
        )

        return {
            "creative_a": creative_a,
            "creative_b": creative_b,
            "diff_summary": diff_summary,
            "key_differences": raw.get("key_differences", []),
            "qualitative_feedback": feedback,
            "model_name": used_model,
            "disclaimer": self.DISCLAIMER,
        }

    def evaluate_creatives_qualitative(
        self,
        *,
        creative_a: str,
        creative_b: str,
        objective: str,
        target_audience: str,
        platform: str,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        if not creative_a.strip() or not creative_b.strip():
            raise ValueError("Both Creative A and Creative B text are required for qualitative evaluation.")

        chosen_model = model_name or self.db.get_setting("gemini_model", "gemini-3.5-flash-lite")
        system_instruction = (
            "You are a Marketing Creative Reviewer. Provide qualitative feedback comparing Creative A and Creative B "
            "on clarity, messaging, audience relevance, and brand consistency. Do NOT fabricate CTR/conversion predictions. "
            "Return ONLY valid JSON with keys: 'clarity', 'messaging', 'audience_relevance', 'brand_consistency', 'summary'."
        )
        user_prompt = (
            f"Objective: {objective}\nAudience: {target_audience}\nPlatform: {platform}\n"
            f"Creative A: {creative_a}\nCreative B: {creative_b}"
        )
        raw = self.gemini.generate_structured_json(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            model_name=chosen_model,
            temperature=0.3,
        )
        raw["diff_summary"] = compute_text_diff_summary(creative_a, creative_b)
        raw["disclaimer"] = self.DISCLAIMER
        return raw
