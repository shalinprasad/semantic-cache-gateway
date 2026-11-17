"""Router interface: pick the small or the large model without calling an LLM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class RouteDecision:
    model: Literal["small", "large"]
    reason: str  # e.g. "rule:hard", recorded in the trace
    score: float  # 0..1, how hard the router thinks the prompt is


class Router(ABC):
    @abstractmethod
    def decide(self, prompt: str, vec: np.ndarray | None) -> RouteDecision: ...
