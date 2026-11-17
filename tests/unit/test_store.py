import time

import pytest

from cache_node.eviction import CostAwarePolicy, LRUPolicy, TTLPolicy
from cache_node.store import SemanticStore
from tests.helpers import DIM, make_entry, near, unit


def store(capacity=100, policy=None) -> SemanticStore:
    return SemanticStore(dim=DIM, capacity_entries=capacity, policy=policy)


async def test_hit_at_threshold_miss_below():
    s = store()
    base = unit(1)
    await s.put(make_entry("a", base))
    hit = s.lookup(near(base, 0.90), threshold=0.85)
    assert hit.hit and hit.entry.entry_id == "a"
    assert hit.similarity == pytest.approx(0.90, abs=1e-3)
    assert hit.entry.embedding == []  # the vector is not echoed back

    miss = s.lookup(near(base, 0.80), threshold=0.85)
    assert not miss.hit and miss.entry is None
    assert miss.similarity == pytest.approx(0.80, abs=1e-3)


async def test_empty_store_is_a_miss():
    res = store().lookup(unit(1), 0.5)
    assert not res.hit and res.similarity is None


async def test_stats_count_correctly():
    s = store()
    base = unit(1)
    await s.put(make_entry("a", base, size_bytes=40))
    await s.put(make_entry("b", unit(2), size_bytes=60))
    s.lookup(base, 0.85)
    s.lookup(base, 0.85)
    s.lookup(unit(99), 0.85)
    st = s.stats()
    assert (st.entries, st.bytes, st.hits, st.lookups, st.evictions) == (2, 100, 2, 3, 0)


async def test_duplicate_entry_id_is_ignored():
    s = store()
    assert await s.put(make_entry("a", unit(1)))
    assert not await s.put(make_entry("a", unit(1)))
    assert len(s) == 1


async def test_delete_and_reset():
    s = store()
    await s.put(make_entry("a", unit(1)))
    await s.put(make_entry("b", unit(2)))
    assert await s.delete("a")
    assert not s.lookup(unit(1), 0.85).hit
    assert s.lookup(unit(2), 0.85).hit
    await s.reset()
    assert len(s) == 0 and s.stats().lookups == 0


async def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError):
        await store().put(make_entry("a", unit(1, dim=8)))


async def test_lru_capacity_plus_one_drops_least_recently_used():
    s = store(capacity=3, policy=LRUPolicy())
    vecs = {name: unit(i) for i, name in enumerate("abcd")}
    for name in "abc":
        await s.put(make_entry(name, vecs[name]))
    s.lookup(vecs["a"], 0.85)  # touch a: b is now the least recently used
    await s.put(make_entry("d", vecs["d"]))
    assert len(s) == 3
    assert not s.lookup(vecs["b"], 0.85).hit
    for name in "acd":
        assert s.lookup(vecs[name], 0.85).hit
    assert s.stats().evictions == 1


async def test_store_survives_heavy_churn():
    """Many more inserts than capacity: deleted labels are reclaimed by rebuilds."""
    s = store(capacity=20, policy=LRUPolicy())
    for i in range(300):
        await s.put(make_entry(f"e{i}", unit(i)))
    assert len(s) == 20
    assert s.lookup(unit(299), 0.99).entry.entry_id == "e299"
    assert not s.lookup(unit(0), 0.99).hit


async def test_ttl_expired_entries_miss_and_are_swept():
    s = store(policy=TTLPolicy(ttl_seconds=60))
    now = time.time()
    await s.put(make_entry("old", unit(1), created_at=now - 120))
    await s.put(make_entry("new", unit(2), created_at=now))
    assert not s.lookup(unit(1), 0.85).hit  # expired entries never answer
    assert s.lookup(unit(2), 0.85).hit
    assert await s.sweep_expired() == 1
    assert len(s) == 1


async def test_cost_aware_evicts_lowest_value_per_byte():
    s = store(capacity=2, policy=CostAwarePolicy())
    await s.put(make_entry("cheap", unit(1), cost_usd=0.0001, size_bytes=1000))
    await s.put(make_entry("pricey", unit(2), cost_usd=0.01, size_bytes=1000))
    await s.put(make_entry("new", unit(3), cost_usd=0.001, size_bytes=1000))
    assert not s.lookup(unit(1), 0.85).hit
    assert s.lookup(unit(2), 0.85).hit


async def test_reconfigure_policy_and_capacity():
    s = store(capacity=10, policy=LRUPolicy())
    for i in range(10):
        await s.put(make_entry(f"e{i}", unit(i), cost_usd=0.001 * (i + 1)))
    await s.reconfigure(policy=CostAwarePolicy(), capacity_entries=4)
    assert len(s) == 4 and s.policy.name == "cost_aware"
    assert s.lookup(unit(9), 0.99).hit  # the most valuable entries survive
    assert not s.lookup(unit(0), 0.99).hit
