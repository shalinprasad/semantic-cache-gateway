"""Pluggable eviction: decides what to remove when a node reaches capacity_entries."""

from __future__ import annotations

import heapq
import time
from abc import ABC, abstractmethod
from collections import OrderedDict

from common.schemas import CacheEntry


class EvictionPolicy(ABC):
    name: str = "base"

    @abstractmethod
    def on_insert(self, entry: CacheEntry) -> None: ...

    @abstractmethod
    def on_access(self, entry: CacheEntry) -> None: ...

    @abstractmethod
    def on_remove(self, entry_id: str) -> None: ...

    @abstractmethod
    def choose_victims(self, n: int) -> list[str]:
        """Entry ids to evict, worst first. May return fewer than n."""

    def is_expired(self, entry: CacheEntry, now: float) -> bool:
        return False

    def expired(self, now: float) -> list[str]:
        """Entry ids that must go regardless of capacity (TTL only)."""
        return []


class LRUPolicy(EvictionPolicy):
    name = "lru"

    def __init__(self) -> None:
        self._order: OrderedDict[str, None] = OrderedDict()  # oldest access first

    def on_insert(self, entry: CacheEntry) -> None:
        self._order[entry.entry_id] = None
        self._order.move_to_end(entry.entry_id)

    def on_access(self, entry: CacheEntry) -> None:
        if entry.entry_id in self._order:
            self._order.move_to_end(entry.entry_id)

    def on_remove(self, entry_id: str) -> None:
        self._order.pop(entry_id, None)

    def choose_victims(self, n: int) -> list[str]:
        out = []
        for entry_id in self._order:
            if len(out) >= n:
                break
            out.append(entry_id)
        return out


class TTLPolicy(EvictionPolicy):
    name = "ttl"

    def __init__(self, ttl_seconds: float = 86_400) -> None:
        self.ttl_seconds = ttl_seconds
        self._created: dict[str, float] = {}

    def on_insert(self, entry: CacheEntry) -> None:
        self._created[entry.entry_id] = entry.created_at

    def on_access(self, entry: CacheEntry) -> None:
        pass  # age, not use, decides

    def on_remove(self, entry_id: str) -> None:
        self._created.pop(entry_id, None)

    def is_expired(self, entry: CacheEntry, now: float) -> bool:
        return now - entry.created_at > self.ttl_seconds

    def expired(self, now: float) -> list[str]:
        cutoff = now - self.ttl_seconds
        return [eid for eid, created in self._created.items() if created < cutoff]

    def choose_victims(self, n: int) -> list[str]:
        victims = self.expired(time.time())
        if len(victims) >= n:
            return victims
        # Not enough expired entries to make room: fall back to the oldest.
        return heapq.nsmallest(n, self._created, key=self._created.__getitem__)


class CostAwarePolicy(EvictionPolicy):
    """Keep what saves the most money per byte: evict the lowest score."""

    name = "cost_aware"

    def __init__(self) -> None:
        self._entries: dict[str, CacheEntry] = {}

    @staticmethod
    def score(entry: CacheEntry) -> float:
        return entry.cost_usd * (1 + entry.hit_count) / max(entry.size_bytes, 1)

    def on_insert(self, entry: CacheEntry) -> None:
        self._entries[entry.entry_id] = entry

    def on_access(self, entry: CacheEntry) -> None:
        pass  # the score reads hit_count from the live entry

    def on_remove(self, entry_id: str) -> None:
        self._entries.pop(entry_id, None)

    def choose_victims(self, n: int) -> list[str]:
        worst = heapq.nsmallest(n, self._entries.values(), key=self.score)
        return [e.entry_id for e in worst]


def make_policy(name: str, ttl_seconds: float = 86_400) -> EvictionPolicy:
    if name == "lru":
        return LRUPolicy()
    if name == "ttl":
        return TTLPolicy(ttl_seconds)
    if name == "cost_aware":
        return CostAwarePolicy()
    raise ValueError(f"unknown eviction policy {name!r}")
