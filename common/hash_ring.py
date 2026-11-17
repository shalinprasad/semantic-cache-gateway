"""Consistent hash ring with virtual nodes (MD5 -> int positions)."""

from __future__ import annotations

import bisect
import hashlib


def _hash(key: str) -> int:
    return int.from_bytes(hashlib.md5(key.encode("utf-8")).digest(), "big")


class ConsistentHashRing:
    def __init__(self, nodes: list[str] | None = None, virtual_nodes: int = 100):
        self.virtual_nodes = virtual_nodes
        self._positions: list[int] = []  # sorted ring positions
        self._owner: dict[int, str] = {}  # position -> physical node
        self._nodes: set[str] = set()
        for node in nodes or []:
            self.add_node(node)

    @property
    def nodes(self) -> list[str]:
        return sorted(self._nodes)

    def add_node(self, node_id: str) -> None:
        if node_id in self._nodes:
            return
        self._nodes.add(node_id)
        for i in range(self.virtual_nodes):
            pos = _hash(f"{node_id}#{i}")
            self._owner[pos] = node_id
            bisect.insort(self._positions, pos)

    def remove_node(self, node_id: str) -> None:
        if node_id not in self._nodes:
            return
        self._nodes.discard(node_id)
        self._positions = [p for p in self._positions if self._owner[p] != node_id]
        self._owner = {p: n for p, n in self._owner.items() if n != node_id}

    def preference_list(self, key: str, n: int) -> list[str]:
        """First n distinct physical nodes clockwise from the key's position."""
        if not self._positions or n <= 0:
            return []
        n = min(n, len(self._nodes))
        start = bisect.bisect_right(self._positions, _hash(key))
        out: list[str] = []
        total = len(self._positions)
        for step in range(total):
            node = self._owner[self._positions[(start + step) % total]]
            if node not in out:
                out.append(node)
                if len(out) == n:
                    break
        return out
