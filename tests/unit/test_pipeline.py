"""QueryPipeline with a fake cache and fake LLMs."""

import numpy as np
import pytest

from common.clustering import ClusterAssigner
from common.config import Price
from common.schemas import QueryRequest
from gateway.cache.coordinator import LookupOutcome, PutOutcome
from gateway.llm.base import CostCalculator
from gateway.pipeline import LLMUnavailable, QueryPipeline
from gateway.router.rules import RuleRouter
from gateway.runtime import RuntimeConfig
from tests.helpers import FakeEmbedder, FakeLLM, make_entry, unit


class FakeCache:
    def __init__(self):
        self.entry = None  # what a lookup returns as a hit
        self.puts = []
        self.lookups = 0
        self.broken = False

    def replicas_for(self, cluster_id):
        return ["node-1", "node-2"], ["node-1", "node-2"]

    async def lookup(self, vec, cluster_id, threshold=None):
        self.lookups += 1
        if self.entry is not None:
            return LookupOutcome(
                hit=True,
                similarity=0.93,
                entry=self.entry,
                replicas=["node-1"],
                answered_by="node-1",
            )
        return LookupOutcome(hit=False, similarity=0.4, replicas=["node-1", "node-2"])

    async def put(self, entry):
        if self.broken:
            raise RuntimeError("cache is down")
        self.puts.append(entry)
        return PutOutcome(acks=2, ok=True)


@pytest.fixture
def parts():
    cache = FakeCache()
    llms = {"small": FakeLLM("small"), "large": FakeLLM("large")}
    runtime = RuntimeConfig()
    pipeline = QueryPipeline(
        embedder=FakeEmbedder(),
        clusters=ClusterAssigner(np.stack([unit(i) for i in range(4)])),
        cache=cache,
        router=RuleRouter(),
        llms=llms,
        costs=CostCalculator(
            {"small": Price(input=0.1, output=0.2), "large": Price(input=1, output=2)}
        ),
        runtime=runtime,
    )
    return pipeline, cache, llms, runtime


async def test_hit_never_calls_an_llm(parts):
    pipeline, cache, llms, _ = parts
    cache.entry = make_entry("a", unit(1), prompt="cached question", answer="cached answer")
    resp = await pipeline.handle(QueryRequest(prompt="a paraphrase"))
    assert resp.source == "cache" and resp.answer == "cached answer"
    assert resp.matched_prompt == "cached question"
    assert resp.similarity == 0.93 and resp.est_cost_usd == 0.0
    # The node's response is reported on a hit...
    assert resp.cache_node.node_id == "node-1" and resp.cache_node.entry_id == "a"
    assert resp.cache_node.matched_prompt == "cached question"
    assert resp.cache_node.similarity == 0.93 and resp.cache_node.answer_model == "fake"
    # ...and the classifier still says how hard the prompt is.
    assert resp.classification.complexity == "simple"
    assert llms["small"].calls == [] and llms["large"].calls == []
    assert cache.puts == []


async def test_miss_calls_exactly_one_llm_then_writes_back(parts):
    pipeline, cache, llms, _ = parts
    resp = await pipeline.handle(QueryRequest(prompt="What is the capital of France?"))
    await pipeline.drain()
    assert resp.source == "small" and resp.matched_prompt is None
    # Nothing from the cache nodes on a miss.
    assert resp.cache_node is None and resp.similarity is None
    assert resp.classification.complexity == "simple"
    assert resp.classification.reason == "rule:easy"
    assert len(llms["small"].calls) == 1 and llms["large"].calls == []
    assert resp.est_cost_usd == pytest.approx((10 * 0.1 + 20 * 0.2) / 1000)
    assert len(cache.puts) == 1
    entry = cache.puts[0]
    assert entry.prompt == "What is the capital of France?"
    assert entry.answer == resp.answer and entry.cost_usd == resp.est_cost_usd
    assert len(entry.embedding) == 16 and entry.cluster_id == resp.cluster_id
    assert len(resp.trace_id) == 32


async def test_hard_prompt_goes_to_the_large_model(parts):
    pipeline, _, llms, _ = parts
    resp = await pipeline.handle(QueryRequest(prompt="Explain consistent hashing"))
    assert resp.source == "large" and len(llms["large"].calls) == 1
    assert resp.model == "fake-large"
    assert resp.classification.complexity == "complex" and resp.classification.score == 1.0


async def test_router_off_and_force_model(parts):
    pipeline, _, llms, runtime = parts
    runtime.router_enabled = False
    assert (await pipeline.handle(QueryRequest(prompt="Explain X"))).source == "small"
    runtime.default_model = "large"
    assert (await pipeline.handle(QueryRequest(prompt="Hi there"))).source == "large"
    forced = await pipeline.handle(QueryRequest(prompt="Explain it", force_model="small"))
    assert forced.source == "small"
    assert forced.classification.complexity == "complex"  # what the classifier thinks, not what ran


async def test_bypass_cache_skips_lookup_and_write_back(parts):
    pipeline, cache, _, _ = parts
    cache.entry = make_entry("a", unit(1))
    resp = await pipeline.handle(QueryRequest(prompt="anything", bypass_cache=True))
    await pipeline.drain()
    assert resp.source == "small" and resp.similarity is None
    assert cache.lookups == 0 and cache.puts == []
    assert resp.shard_nodes == ["node-1", "node-2"]


async def test_cache_write_failure_is_never_shown_to_the_user(parts):
    pipeline, cache, _, _ = parts
    cache.broken = True
    resp = await pipeline.handle(QueryRequest(prompt="still works?"))
    await pipeline.drain()
    assert resp.source == "small"


async def test_falls_back_to_the_other_model_when_one_is_down(parts):
    pipeline, _, llms, _ = parts
    llms["small"].fail = True
    resp = await pipeline.handle(QueryRequest(prompt="Hello"))
    assert resp.source == "large"


async def test_every_llm_down_raises(parts):
    pipeline, _, llms, _ = parts
    llms["small"].fail = llms["large"].fail = True
    with pytest.raises(LLMUnavailable):
        await pipeline.handle(QueryRequest(prompt="Hello"))


async def test_exact_mode_only_reuses_identical_text(parts):
    pipeline, cache, _, runtime = parts
    runtime.cache_mode = "exact"
    cache.entry = make_entry("a", unit(1), prompt="How do I reset my password?")
    paraphrase = await pipeline.handle(QueryRequest(prompt="I forgot my password"))
    assert paraphrase.source == "small"
    same = await pipeline.handle(QueryRequest(prompt="how do I reset my  password?"))
    assert same.source == "cache"
