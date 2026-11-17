"""Hinted handoff: keep writes meant for a down node and replay them when it returns."""

from __future__ import annotations

import logging
from collections import deque

from common.schemas import CacheEntry
from gateway import metrics
from gateway.cache.node_client import ADMIN_TIMEOUT_S, CacheNodeClient, NodeError

log = logging.getLogger(__name__)


class HintStore:
    """In-memory queue of writes per target node (lost if the gateway restarts)."""

    def __init__(self, max_per_node: int = 100_000):
        self.max_per_node = max_per_node
        self._hints: dict[str, deque[CacheEntry]] = {}

    def add(self, target_node: str, entry: CacheEntry) -> None:
        # At the cap the oldest hint is dropped: the cache is best effort.
        queue = self._hints.setdefault(target_node, deque(maxlen=self.max_per_node))
        queue.append(entry)
        metrics.HINTS_PENDING.labels(target_node).set(len(queue))

    def peek(self, target_node: str) -> CacheEntry | None:
        queue = self._hints.get(target_node)
        return queue[0] if queue else None

    def pop(self, target_node: str, entry: CacheEntry) -> None:
        """Drop `entry` from the head of the queue once it has been delivered."""
        queue = self._hints.get(target_node)
        if queue and queue[0] is entry:
            queue.popleft()
        metrics.HINTS_PENDING.labels(target_node).set(len(queue) if queue else 0)

    def pop_all(self, target_node: str) -> list[CacheEntry]:
        queue = self._hints.pop(target_node, None)
        metrics.HINTS_PENDING.labels(target_node).set(0)
        return list(queue) if queue else []

    def pending(self, target_node: str) -> int:
        return len(self._hints.get(target_node, ()))

    def clear(self) -> None:
        for node in list(self._hints):
            self.pop_all(node)


class HintReplayer:
    def __init__(self, hints: HintStore, clients: dict[str, CacheNodeClient]):
        self.hints = hints
        self.clients = clients

    async def replay(self, node_id: str) -> int:
        """Send the node the writes it missed, in order. Returns how many were delivered.

        A hint leaves the queue only after the node acknowledged it, so hints_pending
        stays truthful during a replay and nothing is lost if the node drops again.
        """
        client = self.clients[node_id]
        delivered = 0
        while (entry := self.hints.peek(node_id)) is not None:
            try:
                await client.put(entry, timeout=ADMIN_TIMEOUT_S)
            except NodeError as exc:
                log.warning("hint replay to %s stopped after %d: %s", node_id, delivered, exc)
                return delivered
            self.hints.pop(node_id, entry)
            delivered += 1
        if delivered:
            log.info("replayed %d hints to %s", delivered, node_id)
        return delivered
