"""NodeRegistry (who is in the ring, who is healthy) and HealthChecker."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from common.hash_ring import ConsistentHashRing
from gateway import metrics
from gateway.cache.node_client import CacheNodeClient

log = logging.getLogger(__name__)


class NodeRegistry:
    def __init__(self, node_ids: list[str], virtual_nodes: int = 100, failures_to_down: int = 3):
        self.configured = list(node_ids)  # every node the gateway knows about
        self.virtual_nodes = virtual_nodes
        self.failures_to_down = failures_to_down
        self.ring = ConsistentHashRing(self.configured, virtual_nodes)
        self._down: set[str] = set()
        self._failures: dict[str, int] = dict.fromkeys(self.configured, 0)
        for node in self.configured:
            metrics.NODE_UP.labels(node).set(1)

    # ---- membership -------------------------------------------------------

    @property
    def active(self) -> list[str]:
        """Nodes in the ring (experiments may use a subset of the configured nodes)."""
        return self.ring.nodes

    def set_active(self, node_ids: list[str]) -> None:
        unknown = set(node_ids) - set(self.configured)
        if unknown:
            raise ValueError(f"unknown nodes: {sorted(unknown)}")
        if not node_ids:
            raise ValueError("at least one node must stay in the ring")
        for node in self.configured:
            if node in node_ids:
                self.ring.add_node(node)
            else:
                self.ring.remove_node(node)

    def preference_list(self, key: str) -> list[str]:
        """Every active node, in ring order from the key (down nodes included)."""
        return self.ring.preference_list(key, len(self.ring.nodes))

    # ---- health -----------------------------------------------------------

    def is_alive(self, node_id: str) -> bool:
        return node_id not in self._down

    def alive_nodes(self) -> list[str]:
        return [n for n in self.active if n not in self._down]

    def mark_down(self, node_id: str) -> None:
        if node_id not in self._down:
            self._down.add(node_id)
            metrics.NODE_UP.labels(node_id).set(0)
            log.warning("%s marked DOWN", node_id)

    def mark_up(self, node_id: str) -> None:
        self._failures[node_id] = 0
        if node_id in self._down:
            self._down.discard(node_id)
            metrics.NODE_UP.labels(node_id).set(1)
            log.warning("%s marked UP", node_id)

    def record_failure(self, node_id: str) -> bool:
        """A missed health check or a timed-out call. True if this marked the node down."""
        self._failures[node_id] = self._failures.get(node_id, 0) + 1
        if self._failures[node_id] >= self.failures_to_down and node_id not in self._down:
            self.mark_down(node_id)
            return True
        return False

    def record_success(self, node_id: str) -> None:
        """A successful data call. Only a health check brings a down node back."""
        if node_id not in self._down:
            self._failures[node_id] = 0

    def snapshot(self) -> list[dict]:
        return [
            {
                "node_id": node,
                "in_ring": node in self.ring.nodes,
                "up": node not in self._down,
                "consecutive_failures": self._failures.get(node, 0),
            }
            for node in self.configured
        ]


class HealthChecker:
    """Pings /health on every node; N misses -> down, one success -> up (+ hint replay)."""

    def __init__(
        self,
        registry: NodeRegistry,
        clients: dict[str, CacheNodeClient],
        interval_s: float = 2.0,
        on_up: Callable[[str], Awaitable[None]] | None = None,
        pending: Callable[[str], int] | None = None,
    ):
        self.registry = registry
        self.clients = clients
        self.interval_s = interval_s
        self.on_up = on_up  # replays the node's hints
        self.pending = pending  # how many hints wait for a node

    async def check_once(self) -> None:
        nodes = self.registry.configured
        results = await asyncio.gather(*(self.clients[n].health() for n in nodes))
        for node, healthy in zip(nodes, results, strict=True):
            if not healthy:
                self.registry.record_failure(node)
                continue
            was_down = not self.registry.is_alive(node)
            self.registry.mark_up(node)
            # Replay after a recovery, and also when a healthy node has hints left over
            # from a call that timed out without the node ever being marked down.
            has_hints = self.pending is not None and self.pending(node) > 0
            if (was_down or has_hints) and self.on_up is not None:
                try:
                    await self.on_up(node)
                except Exception:  # replay must never kill the checker
                    log.exception("hint replay for %s failed", node)

    async def run(self) -> None:
        while True:
            try:
                await self.check_once()
            except Exception:
                log.exception("health check round failed")
            await asyncio.sleep(self.interval_s)
