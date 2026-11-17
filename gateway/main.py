"""Gateway app factory. Run: python -m gateway.main (or uvicorn --factory gateway.main:create_app)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI

from common.clustering import ClusterAssigner
from common.config import Settings, get_settings
from common.telemetry import setup_logging, setup_tracing
from gateway.api import router as api_router
from gateway.cache.coordinator import DistributedCacheCoordinator
from gateway.cache.handoff import HintReplayer, HintStore
from gateway.cache.membership import HealthChecker, NodeRegistry
from gateway.cache.node_client import CacheNodeClient
from gateway.llm import CostCalculator, LLMClient, build_llms
from gateway.pipeline import QueryPipeline
from gateway.router import build_router
from gateway.runtime import RuntimeConfig

log = logging.getLogger("gateway")


def create_app(
    settings: Settings | None = None,
    *,
    embedder=None,
    clusters: ClusterAssigner | None = None,
    llms: dict[str, LLMClient] | None = None,
    node_transport: httpx.AsyncBaseTransport | None = None,
    start_health_checker: bool = True,
) -> FastAPI:
    """Build the gateway. The keyword arguments let tests inject fakes."""
    settings = settings or get_settings()
    setup_tracing("gateway", settings.otel_exporter_otlp_endpoint)

    if embedder is None:
        from common.embedding import Embedder

        embedder = Embedder(settings.embedding.model, settings.embedding.dim)
        if settings.embedding.torch_threads > 0:
            embedder.set_torch_threads(settings.embedding.torch_threads)
    clusters = clusters or ClusterAssigner.load(
        settings.clusters.centroids_path, settings.clusters.k, settings.embedding.dim
    )
    llms = llms or build_llms(settings)
    runtime = RuntimeConfig.from_settings(settings)

    node_urls = settings.node_urls()
    http = httpx.AsyncClient(
        transport=node_transport,
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    timeout_s = settings.cache.node_timeout_ms / 1000
    clients = {
        node_id: CacheNodeClient(node_id, url, timeout_s, http)
        for node_id, url in node_urls.items()
    }
    registry = NodeRegistry(
        list(node_urls), settings.cache.virtual_nodes, settings.cache.health_failures_to_down
    )
    hints = HintStore(settings.cache.max_hints_per_node)
    replayer = HintReplayer(hints, clients)
    coordinator = DistributedCacheCoordinator(registry, clients, hints, runtime)
    pipeline = QueryPipeline(
        embedder=embedder,
        clusters=clusters,
        cache=coordinator,
        router=build_router(settings.router),
        llms=llms,
        costs=CostCalculator(settings.prices_usd_per_1k_tokens),
        runtime=runtime,
        embed_workers=settings.embedding.workers,
    )
    checker = HealthChecker(
        registry, clients, settings.cache.health_interval_s, replayer.replay, hints.pending
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(checker.run()) if start_health_checker else None
        log.info(
            "gateway up: nodes=%s N=%d W=%d R=%d tau=%.2f llm=%s",
            list(node_urls), runtime.replication_n, runtime.write_quorum_w,
            runtime.read_quorum_r, runtime.threshold, settings.llm.mode,
        )  # fmt: skip
        yield
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await pipeline.aclose()
        for client in llms.values():
            await client.aclose()
        await http.aclose()

    app = FastAPI(title="LLM Semantic Cache Gateway", lifespan=lifespan)
    app.state.settings = settings
    app.state.runtime = runtime
    app.state.registry = registry
    app.state.clients = clients
    app.state.hints = hints
    app.state.replayer = replayer
    app.state.coordinator = coordinator
    app.state.pipeline = pipeline
    app.state.health_checker = checker
    app.include_router(api_router)
    return app


def main() -> None:
    setup_logging()
    port = int(os.environ.get("GATEWAY_PORT", "8000"))
    uvicorn.run(create_app(), host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    main()
