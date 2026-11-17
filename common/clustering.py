"""ClusterAssigner: vector -> nearest k-means centroid id.

Same meaning -> same cluster -> same shard, so paraphrases meet on one node.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class ClusterAssigner:
    def __init__(self, centroids: np.ndarray):
        if centroids.ndim != 2:
            raise ValueError("centroids must be a (k, dim) array")
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self._sq_norms = (self.centroids**2).sum(axis=1)
        self.k = self.centroids.shape[0]

    @classmethod
    def load(cls, path: str | Path, k: int = 64, dim: int = 384) -> ClusterAssigner:
        path = Path(path)
        if path.exists():
            return cls(np.load(path))
        # Keeps `docker compose up` working before fit_clusters.py has run. Random
        # centroids still shard consistently, but paraphrases split more often.
        log.warning("%s not found: using random centroids. Run workloads/fit_clusters.py", path)
        rng = np.random.default_rng(532)
        centroids = rng.standard_normal((k, dim)).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        return cls(centroids)

    def _distances(self, vec: np.ndarray) -> np.ndarray:
        # ||c - v||^2 = ||c||^2 - 2 c.v + ||v||^2; the last term is the same for every c.
        return self._sq_norms - 2.0 * (self.centroids @ np.asarray(vec, dtype=np.float32))

    def assign(self, vec: np.ndarray) -> int:
        return int(np.argmin(self._distances(vec)))

    def assign_top(self, vec: np.ndarray, n: int = 2) -> list[int]:
        """The n nearest cluster ids, nearest first (for the second-cluster probe)."""
        order = np.argsort(self._distances(vec))[:n]
        return [int(i) for i in order]

    def assign_batch(self, vecs: np.ndarray) -> np.ndarray:
        d = self._sq_norms[None, :] - 2.0 * (np.asarray(vecs, dtype=np.float32) @ self.centroids.T)
        return np.argmin(d, axis=1)
