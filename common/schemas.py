"""Request/response models shared by the gateway and the cache nodes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Source = Literal["cache", "small", "large"]


class QueryRequest(BaseModel):
    prompt: str = Field(min_length=1)  # the user's question
    bypass_cache: bool = False  # for baseline runs (E2 "no cache")
    force_model: Literal["small", "large"] | None = None  # for E2 "no router"


class Classification(BaseModel):
    """What the router's classifier thinks of the prompt (it runs on every request)."""

    complexity: Literal["simple", "complex"]  # complex prompts go to the large model
    reason: str  # e.g. "rule:hard" or "classifier:easy"
    score: float  # 0..1, how hard the prompt looks


class CacheNodeResponse(BaseModel):
    """What the cache node that held the answer returned. Present on a hit only."""

    node_id: str  # the node that answered
    similarity: float
    matched_prompt: str
    entry_id: str
    answer_model: str  # the LLM that wrote the stored answer
    created_at: float  # unix seconds
    hit_count: int  # times this entry has been served, this request included
    saved_cost_usd: float  # what generating the answer cost the first time


class QueryResponse(BaseModel):
    answer: str
    source: Source
    similarity: float | None  # match score on a hit; null on a miss
    matched_prompt: str | None  # the cached question that matched (for wrong-hit scoring)
    shard_nodes: list[str]  # replica set used, e.g. ["node-2", "node-3"]
    latency_ms: float
    est_cost_usd: float  # 0.0 on a hit
    trace_id: str
    cluster_id: int | None = None  # lets the harness count boundary misses
    # The model that wrote the answer, e.g. "qwen2.5:1.5b". On a cache hit this is the
    # model that produced the stored answer; no model ran for this request.
    model: str | None = None
    classification: Classification | None = None
    cache_node: CacheNodeResponse | None = None  # null on a cache miss


class CacheEntry(BaseModel):
    entry_id: str  # uuid4
    prompt: str
    embedding: list[float]  # 384 floats, L2-normalized (empty in lookup responses)
    answer: str
    model: str  # which LLM produced it
    cluster_id: int
    created_at: float  # unix seconds
    last_access: float
    hit_count: int = 0
    cost_usd: float  # what this answer cost to generate
    size_bytes: int


class LookupRequest(BaseModel):
    embedding: list[float]
    threshold: float  # τ
    k: int = 1


class LookupResult(BaseModel):
    hit: bool
    similarity: float | None = None
    entry: CacheEntry | None = None


class NodeStats(BaseModel):
    entries: int
    bytes: int
    hits: int
    lookups: int
    evictions: int


class NodeConfigRequest(BaseModel):
    """Runtime changes pushed from the gateway to every node."""

    eviction: Literal["lru", "ttl", "cost_aware"] | None = None
    capacity_entries: int | None = Field(default=None, gt=0)
    ttl_seconds: float | None = Field(default=None, gt=0)


class AdminConfigRequest(BaseModel):
    """POST /admin/config: everything an experiment may change without a restart."""

    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    router_enabled: bool | None = None
    eviction: Literal["lru", "ttl", "cost_aware"] | None = None
    # Extras used by the experiment harness (E1 baseline, E3, E4, E5, E6).
    cache_mode: Literal["semantic", "exact"] | None = None
    default_model: Literal["small", "large"] | None = None
    replication_n: int | None = Field(default=None, ge=1)
    write_quorum_w: int | None = Field(default=None, ge=1)
    read_quorum_r: int | None = Field(default=None, ge=1)
    capacity_entries: int | None = Field(default=None, gt=0)
    ttl_seconds: float | None = Field(default=None, gt=0)
    nodes: list[str] | None = None  # which configured nodes are in the ring
    probe_second_cluster: bool | None = None
    hot_replication: bool | None = None
    use_shard_thresholds: bool | None = None  # stretch: per-shard τ on/off (needs a loaded file)
    recorded_latency_scale: float | None = Field(default=None, ge=0.0)  # llm.mode recorded only
