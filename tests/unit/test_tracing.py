"""P3-2: one request produces all seven spans with their attributes."""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.helpers import Cluster

EXPECTED = {
    "query": {"source", "latency_ms", "est_cost_usd"},
    "embed": {"duration_ms"},
    "shard_select": {"cluster_id", "replicas"},
    "cache_lookup": {"hit", "nodes_asked", "nodes_failed"},
    "route": {"route.model", "route.reason", "route.score"},
    "llm_call": {"model", "input_tokens", "output_tokens"},
    "write_back": {"acks", "hints_created"},
}


def pipeline_spans(exporter) -> dict:
    """Spans from the request pipeline (the web framework adds its own around them)."""
    return {
        s.name: s
        for s in exporter.get_finished_spans()
        if s.instrumentation_scope.name == "gateway.pipeline"
    }


@pytest.fixture
async def traced():
    cluster = Cluster(3)  # creating the gateway installs the SDK tracer provider
    exporter = InMemorySpanExporter()
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    yield cluster, exporter
    await cluster.aclose()


async def test_a_miss_produces_all_seven_spans(traced):
    cluster, exporter = traced
    resp = await cluster.ask("trace me")
    spans = pipeline_spans(exporter)
    assert set(spans) == set(EXPECTED)
    for name, attrs in EXPECTED.items():
        assert attrs <= set(spans[name].attributes), name
    # Every span belongs to the trace whose id the response reports.
    assert {format(s.context.trace_id, "032x") for s in spans.values()} == {resp["trace_id"]}
    assert spans["route"].attributes["route.reason"] == "rule:easy"
    assert spans["write_back"].attributes["acks"] == 2


async def test_a_hit_skips_route_llm_and_write_back(traced):
    cluster, exporter = traced
    await cluster.ask("trace me twice")
    exporter.clear()
    await cluster.ask("trace me twice")
    spans = pipeline_spans(exporter)
    assert set(spans) == {"query", "embed", "shard_select", "cache_lookup"}
    assert spans["cache_lookup"].attributes["hit"] is True
    assert spans["cache_lookup"].attributes["similarity"] > 0.99
    assert spans["query"].attributes["source"] == "cache"
