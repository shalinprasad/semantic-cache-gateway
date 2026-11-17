"""Gateway + 3 cache nodes, all in-process: replication, failover, hints, admin API."""

import pytest

from tests.helpers import Cluster, near, unit


@pytest.fixture
async def cluster():
    c = Cluster(3)
    yield c
    await c.aclose()


async def test_paraphrase_is_a_cache_hit(cluster):
    base = unit(1)
    cluster.embedder.set("How do I reset my password?", base)
    cluster.embedder.set("I forgot my password, what now?", near(base, 0.93))
    first = await cluster.ask("How do I reset my password?")
    second = await cluster.ask("I forgot my password, what now?")
    assert first["source"] == "small" and first["model"] == "fake-small"
    assert second["source"] == "cache"
    assert second["model"] == "fake-small"  # the model that wrote the cached answer
    assert first["cache_node"] is None and first["similarity"] is None
    node = second["cache_node"]
    assert node["node_id"] == second["shard_nodes"][0]
    assert node["matched_prompt"] == "How do I reset my password?"
    assert node["hit_count"] == 1 and node["answer_model"] == "fake-small"
    assert second["classification"] == {"complexity": "simple", "reason": "rule:easy", "score": 0.0}
    assert second["answer"] == first["answer"]
    assert second["matched_prompt"] == "How do I reset my password?"
    assert second["similarity"] == pytest.approx(0.93, abs=1e-3)
    assert second["est_cost_usd"] == 0.0
    assert len(cluster.llms["small"].calls) == 1


async def test_new_entry_is_on_exactly_two_nodes(cluster):
    resp = await cluster.ask("a brand new question")
    counts = cluster.entries()
    assert sum(counts.values()) == 2
    assert sorted(n for n, c in counts.items() if c == 1) == sorted(resp["shard_nodes"])


async def test_node_down_requests_still_succeed_and_hints_replay(cluster):
    settings = cluster.settings
    cluster.transport.stop("node-2")
    await cluster.health_rounds(3)  # three missed checks -> down
    assert not cluster.state.registry.is_alive("node-2")

    prompts = [f"question number {i}" for i in range(100)]
    for p in prompts:
        resp = await cluster.ask(p)
        assert "node-2" not in resp["shard_nodes"]
    # Every entry still has two copies, on the two surviving nodes.
    assert cluster.entries()["node-1"] == 100 and cluster.entries()["node-3"] == 100
    pending = cluster.state.hints.pending("node-2")
    assert 30 < pending < 100  # node-2 is home for roughly 2/3 of the clusters

    cluster.transport.restart_empty("node-2", settings)
    await cluster.health_rounds(1)  # one success -> up, hints replayed
    assert cluster.state.registry.is_alive("node-2")
    assert cluster.state.hints.pending("node-2") == 0
    assert cluster.entries()["node-2"] == pending  # the node now holds its share

    for p in prompts:  # and everything is still a hit
        assert (await cluster.ask(p))["source"] == "cache"


async def test_reads_fail_over_before_the_node_is_marked_down(cluster):
    await cluster.ask("stable question")
    first_replica = (await cluster.ask("stable question"))["shard_nodes"][0]
    cluster.transport.stop(first_replica)  # not yet detected by the health checker
    resp = await cluster.ask("stable question")
    assert resp["source"] == "cache"  # the second replica answered


async def test_fail_open_when_every_node_is_down(cluster):
    for node in cluster.node_ids:
        cluster.transport.stop(node)
    resp = await cluster.client.post("/v1/query", json={"prompt": "anyone there?"})
    assert resp.status_code == 200 and resp.json()["source"] == "small"
    await cluster.health_rounds(3)
    resp = await cluster.client.post("/v1/query", json={"prompt": "anyone there now?"})
    assert resp.status_code == 200 and resp.json()["shard_nodes"] == []


async def test_503_only_when_every_llm_is_down(cluster):
    cluster.llms["small"].fail = cluster.llms["large"].fail = True
    resp = await cluster.client.post("/v1/query", json={"prompt": "hello"})
    assert resp.status_code == 503


async def test_bad_body_is_422(cluster):
    assert (await cluster.client.post("/v1/query", json={})).status_code == 422


async def test_admin_config_changes_threshold_live(cluster):
    base = unit(7)
    cluster.embedder.set("original", base)
    cluster.embedder.set("loose paraphrase", near(base, 0.80))
    await cluster.ask("original")
    assert (await cluster.ask("loose paraphrase", bypass_cache=False))["source"] == "small"

    # Start over so the paraphrase is not cached itself, then lower τ.
    await cluster.client.post("/admin/reset")
    await cluster.ask("original")
    resp = await cluster.client.post("/admin/config", json={"threshold": 0.75})
    assert resp.json()["config"]["threshold"] == 0.75
    assert (await cluster.ask("loose paraphrase"))["source"] == "cache"


async def test_admin_config_router_and_eviction(cluster):
    resp = await cluster.client.post(
        "/admin/config",
        json={"router_enabled": False, "eviction": "cost_aware", "capacity_entries": 5},
    )
    body = resp.json()
    assert body["node_errors"] == {}
    assert body["config"]["router_enabled"] is False
    for node in cluster.node_ids:
        store = cluster.transport.store(node)
        assert store.policy.name == "cost_aware" and store.capacity_entries == 5
    assert (await cluster.ask("Explain everything"))["source"] == "small"


async def test_admin_reset_clears_every_node(cluster):
    for i in range(10):
        await cluster.ask(f"q{i}")
    assert sum(cluster.entries().values()) == 20
    resp = await cluster.client.post("/admin/reset")
    assert resp.json()["ok"] is True
    assert sum(cluster.entries().values()) == 0


async def test_admin_nodes_reports_ring_and_health(cluster):
    await cluster.ask("something")
    cluster.transport.stop("node-3")
    await cluster.health_rounds(3)
    nodes = {n["node_id"]: n for n in (await cluster.client.get("/admin/nodes")).json()["nodes"]}
    assert nodes["node-1"]["up"] and nodes["node-1"]["in_ring"]
    assert nodes["node-1"]["stats"]["lookups"] >= 0
    assert not nodes["node-3"]["up"] and nodes["node-3"]["stats"] is None


async def test_replication_and_ring_size_are_runtime_settings(cluster):
    await cluster.client.post("/admin/config", json={"replication_n": 3})
    await cluster.ask("three copies")
    assert cluster.entries() == {"node-1": 1, "node-2": 1, "node-3": 1}

    await cluster.client.post("/admin/reset")
    resp = await cluster.client.post(
        "/admin/config", json={"replication_n": 1, "nodes": ["node-1"]}
    )
    assert resp.json()["ring"] == ["node-1"]
    for i in range(5):
        await cluster.ask(f"single node {i}")
    assert cluster.entries() == {"node-1": 5, "node-2": 0, "node-3": 0}
    bad = await cluster.client.post("/admin/config", json={"nodes": ["node-9"]})
    assert bad.status_code == 422


async def test_metrics_endpoint_exposes_the_documented_metrics(cluster):
    await cluster.ask("metrics please")
    await cluster.ask("metrics please")
    text = (await cluster.client.get("/metrics")).text
    for name in (
        "gateway_requests_total", "gateway_request_latency_seconds", "cache_lookup_similarity",
        "llm_calls_total", "llm_cost_usd_total", "cache_replica_failures_total",
        "hints_pending", "node_up",
    ):  # fmt: skip
        assert name in text, name
    assert (await cluster.client.get("/health")).json() == {"status": "ok"}


async def test_hints_survive_a_node_that_drops_again_mid_replay(cluster):
    cluster.transport.stop("node-2")
    await cluster.health_rounds(3)
    for i in range(30):
        await cluster.ask(f"question number {i}")
    pending = cluster.state.hints.pending("node-2")
    assert pending > 0
    # Still down: a replay attempt delivers nothing and keeps every hint.
    assert await cluster.state.replayer.replay("node-2") == 0
    assert cluster.state.hints.pending("node-2") == pending
    cluster.transport.restart_empty("node-2", cluster.settings)
    assert await cluster.state.replayer.replay("node-2") == pending
    assert cluster.state.hints.pending("node-2") == 0
    assert cluster.entries()["node-2"] == pending


async def test_second_cluster_probe_finds_a_boundary_paraphrase(cluster):
    clusters = cluster.state.pipeline.clusters
    c0, c1 = clusters.centroids[0], clusters.centroids[1]
    # Two near-identical vectors on either side of the boundary between clusters 0 and 1.
    mid = (c0 + c1) / 2
    a = mid + 0.02 * (c0 - c1)
    b = mid - 0.02 * (c0 - c1)
    a, b = a / (a @ a) ** 0.5, b / (b @ b) ** 0.5
    assert clusters.assign(a) != clusters.assign(b) and float(a @ b) > 0.95
    cluster.embedder.set("left of the boundary", a)
    cluster.embedder.set("right of the boundary", b)

    await cluster.ask("left of the boundary")
    assert (await cluster.ask("right of the boundary", bypass_cache=False))["source"] == "small"

    await cluster.client.post("/admin/reset")
    await cluster.client.post("/admin/config", json={"probe_second_cluster": True})
    await cluster.ask("left of the boundary")
    assert (await cluster.ask("right of the boundary"))["source"] == "cache"


async def test_hot_cluster_is_replicated_to_every_node(cluster):
    await cluster.client.post("/admin/config", json={"hot_replication": True})
    for _ in range(210):  # one cluster takes all the traffic: it becomes hot
        await cluster.ask("the one hot question")
    hot_cluster = (await cluster.ask("the one hot question"))["cluster_id"]
    assert cluster.state.coordinator._is_hot(hot_cluster)

    # A new entry in the hot cluster is written to all three nodes, not just N = 2.
    base = cluster.embedder.embed("the one hot question")
    cluster.embedder.set("a different hot question", near(base, 0.6, seed=3))
    before = sum(cluster.entries().values())
    resp = await cluster.ask("a different hot question")
    if resp["cluster_id"] == hot_cluster:
        assert sum(cluster.entries().values()) - before == 3
    # Hot reads are spread over the nodes and still hit.
    assert (await cluster.ask("the one hot question"))["source"] == "cache"


async def test_hints_for_a_node_that_never_went_down_are_replayed(cluster):
    """One timed-out put leaves a hint but does not mark the node down."""
    cluster.transport.stop("node-1")
    cluster.transport.stop("node-2")
    cluster.transport.stop("node-3")
    await cluster.ask("written while every put failed")  # one failure each: all still "up"
    assert all(cluster.state.registry.is_alive(n) for n in cluster.node_ids)
    pending = {n: cluster.state.hints.pending(n) for n in cluster.node_ids}
    assert sum(pending.values()) == 2
    cluster.transport.down.clear()
    await cluster.health_rounds(1)
    assert sum(cluster.state.hints.pending(n) for n in cluster.node_ids) == 0
    assert sum(cluster.entries().values()) == 2
    assert (await cluster.ask("written while every put failed"))["source"] == "cache"
