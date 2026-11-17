"""LLMClient interface, LLMResponse and the cost model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from common.config import Price


class LLMError(RuntimeError):
    """The model could not produce an answer (down, timeout, bad response)."""


@dataclass
class LLMResponse:
    text: str
    model: str  # concrete model name, e.g. "qwen2.5:1.5b"
    input_tokens: int
    output_tokens: int
    latency_ms: float
    recorded_missing: bool = False  # recorded mode only: no stored answer for the prompt


class LLMClient(ABC):
    model: str

    @abstractmethod
    async def generate(self, prompt: str) -> LLMResponse: ...

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        pass


class CostCalculator:
    """Dollar estimate from public API prices in config, even for local models."""

    def __init__(self, prices: dict[str, Price]):
        self.prices = prices

    def cost(self, model: str, in_tokens: int, out_tokens: int) -> float:
        """`model` is the tier key: "small" or "large"."""
        price = self.prices.get(model)
        if price is None:
            return 0.0
        return (in_tokens * price.input + out_tokens * price.output) / 1000.0


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters each) for when a backend reports none."""
    return max(1, len(text) // 4)
