"""Gateway routes: /v1/query, /health, /metrics, /admin/*."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request

from common.schemas import AdminConfigRequest, NodeConfigRequest, QueryRequest, QueryResponse
from common.telemetry import metrics_response
from gateway import metrics
from gateway.cache.node_client import NodeError
from gateway.pipeline import LLMUnavailable

router = APIRouter()


@router.post("/v1/query", response_model=QueryResponse)
async def query(req: QueryRequest, request: Request) -> QueryResponse:
    try:
        return await request.app.state.pipeline.handle(req)
    except LLMUnavailable as exc:
        metrics.REQUEST_ERRORS.inc()
        raise HTTPException(503, f"no LLM available: {exc}") from exc
    except Exception:
        metrics.REQUEST_ERRORS.inc()
        raise


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/metrics")
async def prometheus_metrics():
    return metrics_response()


@router.get("/admin/nodes")
async def admin_nodes(request: Request) -> dict:
    """Ring membership, health, pending hints and stats of each node."""
    state = request.app.state

    async def stats(node_id: str):
        try:
            return (await state.clients[node_id].stats()).model_dump()
        except NodeError:
            return None

    nodes = state.registry.snapshot()
    all_stats = await asyncio.gather(*(stats(n["node_id"]) for n in nodes))
    for node, node_stats in zip(nodes, all_stats, strict=True):
        node["url"] = state.clients[node["node_id"]].base_url
        node["hints_pending"] = state.hints.pending(node["node_id"])
        node["stats"] = node_stats
    return {"nodes": nodes, "virtual_nodes": state.registry.virtual_nodes}


@router.get("/admin/config")
async def get_config(request: Request) -> dict:
    return request.app.state.runtime.as_dict()


@router.post("/admin/config")
async def set_config(req: AdminConfigRequest, request: Request) -> dict:
    """Change τ, router on/off, eviction (and the experiment extras) at runtime."""
    state = request.app.state
    if req.nodes is not None:
        try:
            state.registry.set_active(req.nodes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    state.runtime.apply(req)
    if req.recorded_latency_scale is not None:
        # Replay speed of recorded answers (0 = no sleep, for runs where latency is not measured).
        for client in state.pipeline.llms.values():
            if hasattr(client, "latency_scale"):
                client.latency_scale = req.recorded_latency_scale

    node_errors: dict[str, str] = {}
    node_req = NodeConfigRequest(
        eviction=req.eviction, capacity_entries=req.capacity_entries, ttl_seconds=req.ttl_seconds
    )
    if node_req.model_dump(exclude_none=True):
        # Eviction and capacity live on the nodes: push the change to every one.
        async def push(node_id: str) -> None:
            try:
                await state.clients[node_id].configure(node_req)
            except NodeError as exc:
                node_errors[node_id] = str(exc)

        await asyncio.gather(*(push(n) for n in state.registry.configured))

    return {
        "config": state.runtime.as_dict(),
        "ring": state.registry.active,
        "node_errors": node_errors,
    }


@router.post("/admin/reset")
async def reset(request: Request) -> dict:
    """Clear every node's cache between experiment runs."""
    state = request.app.state
    await state.pipeline.drain()  # let in-flight write-backs land before clearing
    state.hints.clear()
    state.coordinator.reset_counters()

    async def clear(node_id: str) -> bool:
        try:
            await state.clients[node_id].reset()
            return True
        except NodeError:
            return False

    nodes = state.registry.configured
    results = await asyncio.gather(*(clear(n) for n in nodes))
    return {"ok": all(results), "nodes": dict(zip(nodes, results, strict=True))}
