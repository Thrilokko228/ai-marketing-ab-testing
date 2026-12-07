"""Service layer for AI Marketing A/B Testing Platform."""

from services.gemini_client import DEFAULT_TEXT_MODELS, GeminiAPIError, GeminiClientService

__all__ = ["DEFAULT_TEXT_MODELS", "GeminiAPIError", "GeminiClientService"]
