"""SemanticStore: one shard = an HNSW index plus the stored answers."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import hnswlib
import numpy as np

from cache_node.eviction import EvictionPolicy, LRUPolicy
from common.schemas import CacheEntry, LookupResult, NodeStats

REBUILD_DELETED_FRACTION = 0.30


class SemanticStore:
    def __init__(
        self,
        dim: int = 384,
        capacity_entries: int = 50_000,
        policy: EvictionPolicy | None = None,
        m: int = 16,
        ef_construction: int = 200,
        ef: int = 50,
        on_evict: Callable[[str, int], None] | None = None,
    ):
        self.dim = dim
        self.capacity_entries = capacity_entries
        self.policy = policy or LRUPolicy()
        self._m, self._ef_construction, self._ef = m, ef_construction, ef
        self._on_evict = on_evict  # (policy_name, count) -> None, for metrics
        self._lock = asyncio.Lock()
        self._entries: dict[int, CacheEntry] = {}  # hnsw label -> entry
        self._labels: dict[str, int] = {}  # entry_id -> hnsw label
        self._bytes = 0
        self.hits = 0
        self.lookups = 0
        self.evictions = 0
        self._new_index()

    # ---- index management -------------------------------------------------

    def _slots(self) -> int:
        # Headroom above capacity: mark_deleted labels keep their slot until a rebuild.
        return self.capacity_entries + max(16, self.capacity_entries // 2)

    def _new_index(self) -> None:
        self._index = hnswlib.Index(space="cosine", dim=self.dim)
        self._index.init_index(
            max_elements=self._slots(), M=self._m, ef_construction=self._ef_construction
        )
        self._index.set_ef(self._ef)
        self._next_label = 0
        self._deleted = 0

    def _rebuild(self) -> None:
        """Drop deleted labels by re-inserting the live entries into a fresh index."""
        live = list(self._entries.values())
        self._new_index()
        self._entries, self._labels = {}, {}
        if not live:
            return
        labels = np.arange(len(live))
        self._index.add_items(np.asarray([e.embedding for e in live], dtype=np.float32), labels)
        for label, entry in zip(labels.tolist(), live, strict=True):
            self._entries[label] = entry
            self._labels[entry.entry_id] = label
        self._next_label = len(live)

    def _remove(self, entry_id: str) -> bool:
        label = self._labels.pop(entry_id, None)
        if label is None:
            return False
        entry = self._entries.pop(label)
        self._bytes -= entry.size_bytes
        self._index.mark_deleted(label)
        self._deleted += 1
        self.policy.on_remove(entry_id)
        return True

    def _evict(self, entry_ids: list[str]) -> int:
        count = sum(self._remove(eid) for eid in entry_ids)
        if count:
            self.evictions += count
            if self._on_evict:
                self._on_evict(self.policy.name, count)
        return count

    # ---- public API -------------------------------------------------------

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, vec, threshold: float, k: int = 1) -> LookupResult:
        """Best stored match and whether its similarity reaches the threshold."""
        self.lookups += 1
        live = len(self._entries)
        if live == 0:
            return LookupResult(hit=False, similarity=None, entry=None)
        query = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        try:
            labels, distances = self._index.knn_query(query, k=min(max(k, 1), live))
        except RuntimeError:
            # hnswlib could not fill k results (many deleted neighbours): a miss.
            return LookupResult(hit=False, similarity=None, entry=None)

        now = time.time()
        for label, distance in zip(labels[0].tolist(), distances[0].tolist(), strict=True):
            entry = self._entries.get(label)
            if entry is None or self.policy.is_expired(entry, now):
                continue
            similarity = 1.0 - float(distance)  # hnswlib cosine space returns 1 - cos
            if similarity < threshold:
                return LookupResult(hit=False, similarity=similarity, entry=None)
            entry.hit_count += 1
            entry.last_access = now
            self.policy.on_access(entry)
            self.hits += 1
            # The caller already has the vector; leave it out of the response.
            return LookupResult(
                hit=True, similarity=similarity, entry=entry.model_copy(update={"embedding": []})
            )
        return LookupResult(hit=False, similarity=None, entry=None)

    async def put(self, entry: CacheEntry) -> bool:
        """Store an entry. Returns False for a duplicate entry_id (e.g. a replayed hint)."""
        if len(entry.embedding) != self.dim:
            raise ValueError(f"embedding has {len(entry.embedding)} dims, expected {self.dim}")
        async with self._lock:
            if entry.entry_id in self._labels:
                return False
            if len(self._entries) >= self.capacity_entries:
                room = len(self._entries) - self.capacity_entries + 1
                batch = max(room, self.capacity_entries // 100)
                self._evict(self.policy.choose_victims(batch))
            slots = self._slots()
            if self._next_label >= slots or self._deleted > REBUILD_DELETED_FRACTION * slots:
                self._rebuild()
            label = self._next_label
            self._next_label += 1
            self._index.add_items(np.asarray([entry.embedding], dtype=np.float32), [label])
            self._entries[label] = entry
            self._labels[entry.entry_id] = label
            self._bytes += entry.size_bytes
            self.policy.on_insert(entry)
            return True

    async def delete(self, entry_id: str) -> bool:
        async with self._lock:
            return self._remove(entry_id)

    async def reset(self) -> None:
        async with self._lock:
            for entry_id in list(self._labels):
                self.policy.on_remove(entry_id)
            self._entries, self._labels, self._bytes = {}, {}, 0
            self.hits = self.lookups = self.evictions = 0
            self._new_index()

    async def sweep_expired(self) -> int:
        """Remove TTL-expired entries; a no-op for the other policies."""
        async with self._lock:
            return self._evict(self.policy.expired(time.time()))

    async def reconfigure(
        self, policy: EvictionPolicy | None = None, capacity_entries: int | None = None
    ) -> None:
        async with self._lock:
            if policy is not None:
                for entry in sorted(self._entries.values(), key=lambda e: e.last_access):
                    policy.on_insert(entry)
                self.policy = policy
            if capacity_entries is not None and capacity_entries != self.capacity_entries:
                self.capacity_entries = capacity_entries
                over = len(self._entries) - capacity_entries
                if over > 0:
                    self._evict(self.policy.choose_victims(over))
                self._rebuild()  # the index was sized for the old capacity

    def stats(self) -> NodeStats:
        return NodeStats(
            entries=len(self._entries),
            bytes=self._bytes,
            hits=self.hits,
            lookups=self.lookups,
            evictions=self.evictions,
        )
