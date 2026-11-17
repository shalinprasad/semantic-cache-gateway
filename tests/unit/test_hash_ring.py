from common.hash_ring import ConsistentHashRing

KEYS = [f"cluster-{i}" for i in range(64)]


def test_preference_list_returns_n_distinct_nodes():
    ring = ConsistentHashRing(["node-1", "node-2", "node-3"])
    for key in KEYS:
        prefs = ring.preference_list(key, 2)
        assert len(prefs) == 2
        assert len(set(prefs)) == 2


def test_preference_list_is_capped_at_node_count_and_stable():
    ring = ConsistentHashRing(["node-1", "node-2", "node-3"])
    assert sorted(ring.preference_list("cluster-7", 10)) == ["node-1", "node-2", "node-3"]
    assert ring.preference_list("cluster-7", 3) == ring.preference_list("cluster-7", 3)
    # A longer list extends a shorter one: replicas beyond N are the fallbacks.
    assert ring.preference_list("cluster-7", 3)[:2] == ring.preference_list("cluster-7", 2)


def test_adding_a_node_moves_about_a_quarter_of_the_keys():
    ring = ConsistentHashRing(["node-1", "node-2", "node-3"])
    before = {k: ring.preference_list(k, 1)[0] for k in KEYS}
    ring.add_node("node-4")
    after = {k: ring.preference_list(k, 1)[0] for k in KEYS}
    moved = [k for k in KEYS if before[k] != after[k]]
    assert 0.10 <= len(moved) / len(KEYS) <= 0.40  # ideal is 1/4
    assert all(after[k] == "node-4" for k in moved)  # keys only move to the new node


def test_removing_a_node_only_moves_its_keys():
    ring = ConsistentHashRing(["node-1", "node-2", "node-3"])
    before = {k: ring.preference_list(k, 1)[0] for k in KEYS}
    ring.remove_node("node-2")
    for key in KEYS:
        owner = ring.preference_list(key, 1)[0]
        assert owner != "node-2"
        if before[key] != "node-2":
            assert owner == before[key]


def test_every_node_owns_a_fair_share():
    ring = ConsistentHashRing(["node-1", "node-2", "node-3"])
    owners = [ring.preference_list(f"key-{i}", 1)[0] for i in range(3000)]
    for node in ring.nodes:
        assert 0.2 < owners.count(node) / len(owners) < 0.47


def test_empty_ring():
    assert ConsistentHashRing().preference_list("x", 2) == []
