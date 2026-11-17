"""LLM clients and the factory that builds the small/large pair from settings."""

from __future__ import annotations

from common.config import ModelSettings, Settings
from gateway.llm.base import CostCalculator, LLMClient, LLMError, LLMResponse
from gateway.llm.ollama_client import OllamaClient
from gateway.llm.openai_client import OpenAICompatibleClient
from gateway.llm.recorded import RecordedAnswerClient, load_recorded

__all__ = [
    "CostCalculator",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "OllamaClient",
    "OpenAICompatibleClient",
    "RecordedAnswerClient",
    "build_live_client",
    "build_llms",
]


def build_live_client(settings: Settings, spec: ModelSettings) -> LLMClient:
    if spec.provider == "openai":
        return OpenAICompatibleClient(
            settings.openai_base_url,
            spec.model,
            api_key=settings.openai_api_key,
            timeout_s=settings.llm.timeout_s,
            max_tokens=settings.llm.max_tokens,
        )
    return OllamaClient(
        settings.ollama_url,
        spec.model,
        timeout_s=settings.llm.timeout_s,
        max_tokens=settings.llm.max_tokens,
    )


def build_llms(settings: Settings) -> dict[str, LLMClient]:
    """{"small": client, "large": client} for llm.mode live or recorded."""
    if settings.llm.mode == "recorded":
        records = load_recorded(settings.llm.recorded_path)
        scale = settings.llm.recorded_latency_scale
        return {tier: RecordedAnswerClient(tier, records, scale) for tier in ("small", "large")}
    return {
        "small": build_live_client(settings, settings.llm.small),
        "large": build_live_client(settings, settings.llm.large),
    }
