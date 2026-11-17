"""QueryPipeline: the whole request path, and the only place that knows it.

embed -> cluster -> replicas -> lookup -> hit, or route -> LLM -> write-back -> respond.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common.clustering import ClusterAssigner
from common.schemas import (
    CacheEntry,
    CacheNodeResponse,
    Classification,
    QueryRequest,
    QueryResponse,
)
from common.telemetry import current_trace_id, get_tracer
from gateway import metrics
from gateway.cache.coordinator import DistributedCacheCoordinator, LookupOutcome
from gateway.llm.base import CostCalculator, LLMClient, LLMError, LLMResponse
from gateway.router.base import RouteDecision, Router
from gateway.runtime import RuntimeConfig

log = logging.getLogger(__name__)
tracer = get_tracer("gateway.pipeline")


class LLMUnavailable(RuntimeError):
    """Every LLM failed; the API layer turns this into a 503."""


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


class QueryPipeline:
    def __init__(
        self,
        embedder,
        clusters: ClusterAssigner,
        cache: DistributedCacheCoordinator,
        router: Router,
        llms: dict[str, LLMClient],
        costs: CostCalculator,
        runtime: RuntimeConfig,
        embed_workers: int = 4,
    ):
        self.embedder = embedder
        self.clusters = clusters
        self.cache = cache
        self.router = router
        self.llms = llms
        self.costs = costs
        self.runtime = runtime
        # Embedding is CPU work; keep it off the event loop.
        self._embed_pool = ThreadPoolExecutor(
            max_workers=max(1, embed_workers), thread_name_prefix="embed"
        )
        self._background: set[asyncio.Task] = set()

    # ---- steps ------------------------------------------------------------

    async def _embed(self, prompt: str) -> np.ndarray:
        with tracer.start_as_current_span("embed") as span:
            t0 = time.perf_counter()
            loop = asyncio.get_running_loop()
            vec = await loop.run_in_executor(self._embed_pool, self.embedder.embed, prompt)
            span.set_attribute("duration_ms", (time.perf_counter() - t0) * 1000)
            return vec

    async def _lookup(self, prompt: str, vec: np.ndarray, cluster_ids: list[int]) -> LookupOutcome:
        with tracer.start_as_current_span("cache_lookup") as span:
            res = await self.cache.lookup(vec, cluster_ids[0])
            if not res.hit and len(cluster_ids) > 1:
                # Boundary fix: a paraphrase may sit in the neighbouring cluster.
                second = await self.cache.lookup(vec, cluster_ids[1])
                if second.hit:
                    res = second
            if res.hit and self.runtime.cache_mode == "exact":
                # E1 baseline: an exact-match cache only reuses identical text.
                if not _same_text(res.entry.prompt, prompt):
                    res.hit, res.entry = False, None
            if res.similarity is not None:
                metrics.LOOKUP_SIMILARITY.observe(res.similarity)
                span.set_attribute("similarity", res.similarity)
            span.set_attribute("hit", res.hit)
            span.set_attribute("nodes_asked", res.nodes_asked)
            span.set_attribute("nodes_failed", res.nodes_failed)
            return res

    def _classify(self, prompt: str, vec: np.ndarray) -> RouteDecision | None:
        """The router's view of the prompt. Microseconds, so it runs on every request and
        is reported even when the cache answers or the model is forced."""
        try:
            return self.router.decide(prompt, vec)
        except Exception:
            log.exception("router failed to classify the prompt")
            return None

    def _route(
        self, req: QueryRequest, vec: np.ndarray, classified: RouteDecision | None
    ) -> RouteDecision:
        with tracer.start_as_current_span("route") as span:
            if req.force_model:
                decision = RouteDecision(model=req.force_model, reason="forced", score=0.0)
            elif not self.runtime.router_enabled:
                decision = RouteDecision(
                    model=self.runtime.default_model, reason="router:off", score=0.0
                )
            else:
                decision = classified or RouteDecision(
                    model=self.runtime.default_model, reason="router:error", score=0.0
                )
            span.set_attribute("route.model", decision.model)
            span.set_attribute("route.reason", decision.reason)
            span.set_attribute("route.score", decision.score)
            return decision

    async def _generate(self, prompt: str, model: str) -> tuple[str, LLMResponse]:
        """Call the chosen model; if it is down, try the other one before giving up."""
        order = [model] + [m for m in self.llms if m != model]
        last_error: Exception | None = None
        for tier in order:
            with tracer.start_as_current_span("llm_call") as span:
                span.set_attribute("model", tier)
                try:
                    out = await self.llms[tier].generate(prompt)
                except LLMError as exc:
                    span.record_exception(exc)
                    log.warning("LLM %s failed: %s", tier, exc)
                    last_error = exc
                    continue
                span.set_attribute("input_tokens", out.input_tokens)
                span.set_attribute("output_tokens", out.output_tokens)
                if out.recorded_missing:
                    metrics.RECORDED_MISSING.labels(tier).inc()
                return tier, out
        raise LLMUnavailable(str(last_error))

    async def _write_back(self, entry: CacheEntry) -> None:
        with tracer.start_as_current_span("write_back") as span:
            try:
                out = await self.cache.put(entry)
                span.set_attribute("acks", out.acks)
                span.set_attribute("hints_created", out.hints_created)
            except Exception:  # never shown to the user
                metrics.WRITE_BACK_FAILURES.inc()
                log.exception("write-back failed")

    def _make_entry(
        self, prompt: str, vec: np.ndarray, cluster_id: int, out: LLMResponse, cost_usd: float
    ) -> CacheEntry:
        now = time.time()
        return CacheEntry(
            entry_id=str(uuid.uuid4()),
            prompt=prompt,
            embedding=np.asarray(vec, dtype=np.float32).tolist(),
            answer=out.text,
            model=out.model,
            cluster_id=cluster_id,
            created_at=now,
            last_access=now,
            cost_usd=cost_usd,
            size_bytes=len(prompt.encode()) + len(out.text.encode()),
        )

    def _respond(
        self,
        answer: str,
        source: str,
        res: LookupOutcome | None,
        t0: float,
        cluster_id: int,
        cost_usd: float,
        span,
        model_name: str,
        classified: RouteDecision | None,
    ) -> QueryResponse:
        latency_ms = (time.perf_counter() - t0) * 1000
        hit = source == "cache"
        metrics.REQUESTS.labels(source).inc()
        metrics.REQUEST_LATENCY.labels(source).observe(latency_ms / 1000)
        span.set_attribute("source", source)
        span.set_attribute("model", model_name)
        span.set_attribute("latency_ms", latency_ms)
        span.set_attribute("est_cost_usd", cost_usd)
        replicas = res.replicas if res is not None else self.cache.replicas_for(cluster_id)[1]
        classification = None
        if classified is not None:
            classification = Classification(
                complexity="complex" if classified.model == "large" else "simple",
                reason=classified.reason,
                score=classified.score,
            )
            span.set_attribute("complexity", classification.complexity)
        # Cache-node data is reported only when a node actually held the answer.
        cache_node = None
        if hit and res is not None and res.entry is not None:
            entry = res.entry
            cache_node = CacheNodeResponse(
                node_id=res.answered_by or "",
                similarity=res.similarity,
                matched_prompt=entry.prompt,
                entry_id=entry.entry_id,
                answer_model=entry.model,
                created_at=entry.created_at,
                hit_count=entry.hit_count,
                saved_cost_usd=entry.cost_usd,
            )
        return QueryResponse(
            answer=answer,
            source=source,
            similarity=cache_node.similarity if cache_node else None,
            matched_prompt=cache_node.matched_prompt if cache_node else None,
            shard_nodes=replicas,
            latency_ms=round(latency_ms, 3),
            est_cost_usd=cost_usd,
            trace_id=current_trace_id(),
            cluster_id=cluster_id,
            model=model_name,
            classification=classification,
            cache_node=cache_node,
        )

    # ---- the request path -------------------------------------------------

    async def handle(self, req: QueryRequest) -> QueryResponse:
        with tracer.start_as_current_span("query") as span:
            t0 = time.perf_counter()
            vec = await self._embed(req.prompt)

            with tracer.start_as_current_span("shard_select") as shard_span:
                probe = 2 if self.runtime.probe_second_cluster else 1
                cluster_ids = (
                    self.clusters.assign_top(vec, probe)
                    if probe > 1
                    else [self.clusters.assign(vec)]
                )
                cluster_id = cluster_ids[0]
                shard_span.set_attribute("cluster_id", cluster_id)
                shard_span.set_attribute("replicas", self.cache.replicas_for(cluster_id)[1])

            classified = self._classify(req.prompt, vec)
            res = None
            if not req.bypass_cache:
                res = await self._lookup(req.prompt, vec, cluster_ids)
                if res.hit:
                    metrics.COST_SAVED.inc(res.entry.cost_usd)
                    return self._respond(
                        res.entry.answer,
                        "cache",
                        res,
                        t0,
                        cluster_id,
                        0.0,
                        span,
                        res.entry.model,
                        classified,
                    )

            decision = self._route(req, vec, classified)
            model, llm_out = await self._generate(req.prompt, decision.model)
            cost_usd = self.costs.cost(model, llm_out.input_tokens, llm_out.output_tokens)
            metrics.LLM_CALLS.labels(model).inc()
            metrics.LLM_COST.labels(model).inc(cost_usd)

            if not req.bypass_cache:
                # Respond first; replication happens in the background (W acks).
                entry = self._make_entry(req.prompt, vec, cluster_id, llm_out, cost_usd)
                task = asyncio.create_task(self._write_back(entry))
                self._background.add(task)
                task.add_done_callback(self._background.discard)
            return self._respond(
                llm_out.text, model, res, t0, cluster_id, cost_usd, span, llm_out.model, classified
            )

    async def drain(self) -> None:
        """Wait for pending write-backs (tests and shutdown)."""
        if self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    async def aclose(self) -> None:
        await self.drain()
        self._embed_pool.shutdown(wait=False)
