"""Routers and the factory that picks one from settings."""

from __future__ import annotations

import logging
from pathlib import Path

from common.config import RouterSettings
from gateway.router.base import RouteDecision, Router
from gateway.router.rules import RuleRouter

__all__ = ["RouteDecision", "Router", "RuleRouter", "build_router"]

log = logging.getLogger(__name__)


def build_router(cfg: RouterSettings) -> Router:
    if cfg.type == "classifier":
        if Path(cfg.model_path).exists():
            from gateway.router.classifier import EmbeddingClassifierRouter

            return EmbeddingClassifierRouter(cfg.model_path, cfg.threshold)
        log.warning("%s not found: falling back to the rule router", cfg.model_path)
    return RuleRouter(cfg.hard_words, cfg.max_easy_words)
