"""Prometheus metrics owned by the gateway (cache_entries and evictions live on the nodes)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
SIMILARITY_BUCKETS = tuple(round(0.5 + 0.02 * i, 2) for i in range(26))  # 0.50 .. 1.00

REQUESTS = Counter("gateway_requests_total", "Answered requests", ["source"])
REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds", "End-to-end latency", ["source"], buckets=LATENCY_BUCKETS
)
REQUEST_ERRORS = Counter("gateway_request_errors_total", "Requests that returned an error")
LOOKUP_SIMILARITY = Histogram(
    "cache_lookup_similarity", "Best similarity returned by a lookup", buckets=SIMILARITY_BUCKETS
)
LLM_CALLS = Counter("llm_calls_total", "LLM calls", ["model"])
LLM_COST = Counter("llm_cost_usd_total", "Estimated dollars spent on LLM calls", ["model"])
COST_SAVED = Counter(
    "cache_cost_saved_usd_total",
    "Generation cost avoided by cache hits (cost of the stored answer)",
)
REPLICA_FAILURES = Counter(
    "cache_replica_failures_total", "Failed calls to a cache node", ["node", "op"]
)
WRITE_BACK_FAILURES = Counter(
    "cache_write_back_failures_total", "Write-backs that did not reach W acks"
)
SHARD_REQUESTS = Counter("cache_shard_requests_total", "Lookups sent to each node", ["node"])
HINTS_PENDING = Gauge("hints_pending", "Writes waiting for a down node", ["node"])
NODE_UP = Gauge("node_up", "1 if the cache node passes health checks", ["node"])
RECORDED_MISSING = Counter(
    "llm_recorded_missing_total", "Recorded-mode prompts with no recorded answer", ["model"]
)
