import time

import pytest

from cache_node.eviction import CostAwarePolicy, LRUPolicy, TTLPolicy, make_policy
from tests.helpers import make_entry, unit


def entries(n):
    return [make_entry(f"e{i}", unit(i), created_at=1000.0 + i) for i in range(n)]


def test_lru_evicts_least_recently_used_first():
    policy = LRUPolicy()
    es = entries(3)
    for e in es:
        policy.on_insert(e)
    policy.on_access(es[0])
    assert policy.choose_victims(2) == ["e1", "e2"]
    policy.on_remove("e1")
    assert policy.choose_victims(5) == ["e2", "e0"]


def test_ttl_drops_expired():
    policy = TTLPolicy(ttl_seconds=100)
    now = time.time()
    old = make_entry("old", unit(1), created_at=now - 500)
    fresh = make_entry("fresh", unit(2), created_at=now - 5)
    policy.on_insert(old)
    policy.on_insert(fresh)
    assert policy.expired(now) == ["old"]
    assert policy.is_expired(old, now) and not policy.is_expired(fresh, now)
    assert policy.choose_victims(1) == ["old"]


def test_ttl_falls_back_to_oldest_when_nothing_expired():
    policy = TTLPolicy(ttl_seconds=10_000)
    now = time.time()
    for i in range(3):
        policy.on_insert(make_entry(f"e{i}", unit(i), created_at=now - i))
    assert policy.choose_victims(2) == ["e2", "e1"]


def test_cost_aware_score_and_order():
    policy = CostAwarePolicy()
    low = make_entry("low", unit(1), cost_usd=0.001, size_bytes=1000, hit_count=0)
    popular = make_entry("popular", unit(2), cost_usd=0.001, size_bytes=1000, hit_count=9)
    big = make_entry("big", unit(3), cost_usd=0.001, size_bytes=100_000, hit_count=0)
    for e in (low, popular, big):
        policy.on_insert(e)
    assert policy.score(popular) == pytest.approx(0.001 * 10 / 1000)
    assert policy.choose_victims(2) == ["big", "low"]


def test_make_policy():
    assert make_policy("lru").name == "lru"
    assert make_policy("ttl", 5).ttl_seconds == 5
    assert make_policy("cost_aware").name == "cost_aware"
    with pytest.raises(ValueError):
        make_policy("random")
