"""RuleRouter: keyword + length rules. Microseconds, no model."""

from __future__ import annotations

from common.config import DEFAULT_HARD_WORDS
from gateway.router.base import RouteDecision, Router


class RuleRouter(Router):
    def __init__(self, hard_words: list[str] | None = None, max_easy_words: int = 25):
        self.hard_words = [w.lower() for w in (hard_words or DEFAULT_HARD_WORDS)]
        self.max_easy_words = max_easy_words

    def decide(self, prompt: str, vec=None) -> RouteDecision:
        p = prompt.lower()
        words = len(p.split())
        if words > self.max_easy_words or any(w in p for w in self.hard_words):
            return RouteDecision(model="large", reason="rule:hard", score=1.0)
        return RouteDecision(model="small", reason="rule:easy", score=0.0)
