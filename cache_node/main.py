"""FastAPI app for one cache node. Run: python -m cache_node.main (NODE_ID, PORT from env)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from cache_node.api import CACHE_EVICTIONS, router
from cache_node.eviction import make_policy
from cache_node.store import SemanticStore
from common.config import Settings, get_settings
from common.telemetry import setup_logging

log = logging.getLogger("cache_node")


async def _ttl_sweeper(store: SemanticStore, interval_s: float) -> None:
    while True:
        await asyncio.sleep(interval_s)
        removed = await store.sweep_expired()
        if removed:
            log.info("ttl sweep removed %d entries", removed)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    cache = settings.cache
    node_id = settings.node_id

    store = SemanticStore(
        dim=settings.embedding.dim,
        capacity_entries=cache.capacity_entries,
        policy=make_policy(cache.eviction, cache.ttl_seconds),
        m=cache.hnsw_m,
        ef_construction=cache.hnsw_ef_construction,
        ef=cache.hnsw_ef,
        on_evict=lambda policy, n: CACHE_EVICTIONS.labels(node_id, policy).inc(n),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        sweeper = asyncio.create_task(_ttl_sweeper(store, cache.ttl_sweep_s))
        log.info("%s up: capacity=%d eviction=%s", node_id, cache.capacity_entries, cache.eviction)
        yield
        sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sweeper

    app = FastAPI(title=f"cache-node {node_id}", lifespan=lifespan)
    app.state.store = store
    app.state.node_id = node_id
    app.state.ttl_seconds = cache.ttl_seconds
    app.include_router(router)
    return app


def main() -> None:
    setup_logging()
    settings = get_settings()
    uvicorn.run(create_app(settings), host="0.0.0.0", port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
