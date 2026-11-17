"""Cache node routes. Internal: only the gateway calls these."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from prometheus_client import Counter, Gauge

from cache_node.eviction import make_policy
from cache_node.store import SemanticStore
from common.schemas import CacheEntry, LookupRequest, LookupResult, NodeConfigRequest, NodeStats
from common.telemetry import metrics_response

CACHE_ENTRIES = Gauge("cache_entries", "Entries stored on this node", ["node"])
CACHE_BYTES = Gauge("cache_bytes", "Bytes of prompts and answers stored on this node", ["node"])
CACHE_EVICTIONS = Counter("cache_evictions_total", "Entries evicted", ["node", "policy"])
NODE_LOOKUPS = Counter("cache_node_lookups_total", "Lookups served by this node", ["node", "hit"])

router = APIRouter()


def _store(request: Request) -> SemanticStore:
    return request.app.state.store


@router.post("/lookup", response_model=LookupResult)
async def lookup(req: LookupRequest, request: Request) -> LookupResult:
    store = _store(request)
    if len(req.embedding) != store.dim:
        raise HTTPException(422, f"embedding must have {store.dim} dims")
    result = store.lookup(req.embedding, req.threshold, req.k)
    NODE_LOOKUPS.labels(request.app.state.node_id, str(result.hit).lower()).inc()
    return result


@router.post("/put")
async def put(entry: CacheEntry, request: Request) -> dict:
    try:
        await _store(request).put(entry)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"ok": True}


@router.delete("/entry/{entry_id}")
async def delete(entry_id: str, request: Request) -> dict:
    await _store(request).delete(entry_id)
    return {"ok": True}


@router.post("/reset")
async def reset(request: Request) -> dict:
    await _store(request).reset()
    return {"ok": True}


@router.post("/config")
async def config(req: NodeConfigRequest, request: Request) -> dict:
    """Switch eviction policy or capacity at runtime (experiment E6)."""
    state = request.app.state
    if req.ttl_seconds is not None:
        state.ttl_seconds = req.ttl_seconds
    policy = None
    if req.eviction is not None or req.ttl_seconds is not None:
        policy = make_policy(req.eviction or state.store.policy.name, state.ttl_seconds)
    await state.store.reconfigure(policy=policy, capacity_entries=req.capacity_entries)
    return {
        "ok": True,
        "eviction": state.store.policy.name,
        "capacity_entries": state.store.capacity_entries,
    }


@router.get("/health")
async def health(request: Request) -> dict:
    return {"status": "ok", "node_id": request.app.state.node_id}


@router.get("/stats", response_model=NodeStats)
async def stats(request: Request) -> NodeStats:
    return _store(request).stats()


@router.get("/metrics")
async def metrics(request: Request):
    s = _store(request).stats()
    CACHE_ENTRIES.labels(request.app.state.node_id).set(s.entries)
    CACHE_BYTES.labels(request.app.state.node_id).set(s.bytes)
    return metrics_response()
