"""DistributedCacheCoordinator: all distribution logic (replicas, quorums, failover).

Cache nodes are deliberately dumb; this class decides who is asked and who is written.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field

import numpy as np

from common.schemas import CacheEntry, LookupResult
from gateway import metrics
from gateway.cache.handoff import HintStore
from gateway.cache.membership import NodeRegistry
from gateway.cache.node_client import CacheNodeClient, NodeError
from gateway.runtime import RuntimeConfig

log = logging.getLogger(__name__)

HOT_MIN_SAMPLES = 200  # lookups needed before a cluster can count as hot
HOT_DECAY_AT = 10_000  # halve the counters here so "hot" follows recent traffic


@dataclass
class LookupOutcome:
    """A LookupResult plus what the coordinator did to get it (for the trace)."""

    hit: bool = False
    similarity: float | None = None
    entry: CacheEntry | None = None
    answered_by: str | None = None  # the node whose result was kept
    replicas: list[str] = field(default_factory=list)  # replica set for this key
    nodes_asked: list[str] = field(default_factory=list)
    nodes_failed: list[str] = field(default_factory=list)


@dataclass
class PutOutcome:
    acks: int = 0
    hints_created: int = 0
    ok: bool = False  # reached W acks
    targets: list[str] = field(default_factory=list)


class DistributedCacheCoordinator:
    def __init__(
        self,
        registry: NodeRegistry,
        clients: dict[str, CacheNodeClient],
        hints: HintStore,
        runtime: RuntimeConfig,
    ):
        self.registry = registry
        self.clients = clients
        self.hints = hints
        self.runtime = runtime
        self._cluster_hits: dict[int, int] = {}
        self._cluster_total = 0

    # ---- replica selection ------------------------------------------------

    def replicas_for(self, cluster_id: int) -> tuple[list[str], list[str]]:
        """(home, targets): the first N nodes of the ring, and the first N alive ones.

        When a home node is down the list walks further clockwise, so a write
        still gets N copies where possible.
        """
        full = self.registry.preference_list(f"cluster-{cluster_id}")
        n = max(1, min(self.runtime.replication_n, len(full)))
        home = full[:n]
        alive = [node for node in full if self.registry.is_alive(node)]
        if self._is_hot(cluster_id):
            return home, alive  # hot cluster: every alive node is a replica
        return home, alive[:n]

    def _note_lookup(self, cluster_id: int) -> None:
        self._cluster_hits[cluster_id] = self._cluster_hits.get(cluster_id, 0) + 1
        self._cluster_total += 1
        if self._cluster_total >= HOT_DECAY_AT:
            self._cluster_hits = {c: n // 2 for c, n in self._cluster_hits.items() if n > 1}
            self._cluster_total = sum(self._cluster_hits.values())

    def _is_hot(self, cluster_id: int) -> bool:
        if not self.runtime.hot_replication or self._cluster_total < HOT_MIN_SAMPLES:
            return False
        share = self._cluster_hits.get(cluster_id, 0) / self._cluster_total
        return share > self.runtime.hot_share

    def reset_counters(self) -> None:
        self._cluster_hits, self._cluster_total = {}, 0

    # ---- read -------------------------------------------------------------

    async def _ask(self, node: str, embedding: list[float], threshold: float):
        metrics.SHARD_REQUESTS.labels(node).inc()
        try:
            result = await self.clients[node].lookup(embedding, threshold)
        except NodeError as exc:
            metrics.REPLICA_FAILURES.labels(node, "lookup").inc()
            self.registry.record_failure(node)
            log.debug("lookup failed: %s", exc)
            return None
        self.registry.record_success(node)
        return result

    async def lookup(
        self, vec: np.ndarray, cluster_id: int, threshold: float | None = None
    ) -> LookupOutcome:
        """Ask R replicas in parallel and keep the best match. Never raises: a dead
        cache is a miss, so the gateway fails open to the LLM."""
        self._note_lookup(cluster_id)
        tau = self.runtime.threshold_for(cluster_id) if threshold is None else threshold
        home, targets = self.replicas_for(cluster_id)
        outcome = LookupOutcome(replicas=targets)
        if not targets:
            return outcome

        r = max(1, min(self.runtime.read_quorum_r, len(targets)))
        if self._is_hot(cluster_id):
            # Spread a hot cluster's reads; fall back to a home replica that has
            # the entries written before the cluster became hot.
            first = random.sample(targets, r)
            backups = [n for n in home if n in targets and n not in first]
        else:
            first, backups = targets[:r], targets[r:]

        embedding = np.asarray(vec, dtype=np.float32).tolist()
        results: list[tuple[str, LookupResult]] = []
        try:
            answers = await asyncio.gather(*(self._ask(n, embedding, tau) for n in first))
            outcome.nodes_asked = list(first)
            for node, answer in zip(first, answers, strict=True):
                if answer is None:
                    outcome.nodes_failed.append(node)
                else:
                    results.append((node, answer))
            # Every asked replica failed (or a hot read missed): try the next ones.
            for node in backups:
                if any(r.hit for _, r in results) or (results and not self._is_hot(cluster_id)):
                    break
                outcome.nodes_asked.append(node)
                answer = await self._ask(node, embedding, tau)
                if answer is None:
                    outcome.nodes_failed.append(node)
                else:
                    results.append((node, answer))
        except Exception:  # fail open on anything unexpected
            log.exception("cache lookup failed; treating as a miss")
            return outcome

        if results:
            node, best = max(results, key=lambda nr: (nr[1].hit, nr[1].similarity or -1.0))
            outcome.hit, outcome.similarity, outcome.entry = best.hit, best.similarity, best.entry
            outcome.answered_by = node
        return outcome

    # ---- write ------------------------------------------------------------

    async def put(self, entry: CacheEntry) -> PutOutcome:
        """Write to N replicas in parallel; done when W ack. Down nodes get a hint."""
        home, targets = self.replicas_for(entry.cluster_id)
        outcome = PutOutcome(targets=targets)

        for node in home:
            if node not in targets:  # a home replica is down
                self.hints.add(node, entry)
                outcome.hints_created += 1

        body = entry.model_dump_json().encode()

        async def send(node: str) -> bool:
            try:
                await self.clients[node].put(entry, body=body)
            except NodeError as exc:
                metrics.REPLICA_FAILURES.labels(node, "put").inc()
                self.registry.record_failure(node)
                log.debug("put failed: %s", exc)
                return False
            self.registry.record_success(node)
            return True

        acked = await asyncio.gather(*(send(node) for node in targets))
        for node, ok in zip(targets, acked, strict=True):
            if ok:
                outcome.acks += 1
            else:
                self.hints.add(node, entry)
                outcome.hints_created += 1

        needed = max(1, min(self.runtime.write_quorum_w, max(len(targets), 1)))
        outcome.ok = outcome.acks >= needed
        if not outcome.ok:
            metrics.WRITE_BACK_FAILURES.inc()
            log.warning("write-back got %d/%d acks for %s", outcome.acks, needed, entry.entry_id)
        return outcome
