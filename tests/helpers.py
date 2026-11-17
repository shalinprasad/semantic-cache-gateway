"""Fakes shared by the unit tests: no model download, no network, no LLM."""

from __future__ import annotations

import zlib

import httpx
import numpy as np

from cache_node.main import create_app as create_node_app
from common.clustering import ClusterAssigner
from common.config import EmbeddingSettings, Settings
from common.schemas import CacheEntry
from gateway.llm.base import LLMClient, LLMError, LLMResponse
from gateway.main import create_app as create_gateway_app

DIM = 16


def unit(seed: int, dim: int = DIM) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def near(vec: np.ndarray, similarity: float, seed: int = 0) -> np.ndarray:
    """A unit vector whose cosine similarity to `vec` is exactly `similarity`."""
    other = np.random.default_rng(1000 + seed).standard_normal(vec.shape[0]).astype(np.float32)
    other -= other.dot(vec) * vec
    other /= np.linalg.norm(other)
    out = similarity * vec + np.sqrt(1 - similarity**2) * other
    return (out / np.linalg.norm(out)).astype(np.float32)


def make_entry(entry_id: str, vec: np.ndarray, **kw) -> CacheEntry:
    defaults = dict(
        entry_id=entry_id, prompt=f"prompt {entry_id}", embedding=vec.tolist(),
        answer=f"answer {entry_id}", model="fake", cluster_id=0, created_at=1000.0,
        last_access=1000.0, cost_usd=0.001, size_bytes=100,
    )  # fmt: skip
    defaults.update(kw)
    return CacheEntry(**defaults)


class FakeEmbedder:
    """Texts get a fixed vector: registered explicitly, else derived from the text."""

    def __init__(self, dim: int = DIM):
        self.dim = dim
        self.vectors: dict[str, np.ndarray] = {}

    def set(self, text: str, vec: np.ndarray) -> None:
        self.vectors[text] = vec

    def embed(self, text: str) -> np.ndarray:
        if text not in self.vectors:
            self.vectors[text] = unit(zlib.crc32(text.encode()), self.dim)
        return self.vectors[text]


class FakeLLM(LLMClient):
    def __init__(self, tier: str, fail: bool = False):
        self.model = f"fake-{tier}"
        self.tier = tier
        self.fail = fail
        self.calls: list[str] = []

    async def generate(self, prompt: str) -> LLMResponse:
        self.calls.append(prompt)
        if self.fail:
            raise LLMError(f"{self.model} is down")
        return LLMResponse(
            text=f"{self.tier} answer to: {prompt}", model=self.model,
            input_tokens=10, output_tokens=20, latency_ms=1.0,
        )  # fmt: skip


class ClusterTransport(httpx.AsyncBaseTransport):
    """Routes http://<node-id>/... to in-process cache node apps; nodes can be 'stopped'."""

    def __init__(self, apps: dict[str, object]):
        self._factories = dict(apps)
        self._transports = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}
        self.down: set[str] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in self.down:
            raise httpx.ConnectError(f"{host} is down", request=request)
        return await self._transports[host].handle_async_request(request)

    def stop(self, host: str) -> None:
        self.down.add(host)

    def restart_empty(self, host: str, settings: Settings) -> None:
        """A restarted node comes back with an empty cache."""
        app = create_node_app(settings.model_copy(update={"node_id": host}))
        self._transports[host] = httpx.ASGITransport(app=app)
        self.down.discard(host)

    def store(self, host: str):
        return self._transports[host].app.state.store


class Cluster:
    """A gateway plus N cache nodes, all in-process."""

    def __init__(self, n_nodes: int = 3, **cache_overrides):
        self.node_ids = [f"node-{i + 1}" for i in range(n_nodes)]
        base = Settings()
        self.settings = base.model_copy(
            update={
                "embedding": EmbeddingSettings(dim=DIM),
                "cache": base.cache.model_copy(update=cache_overrides),
                "cache_nodes": ",".join(f"{n}=http://{n}" for n in self.node_ids),
                "otel_exporter_otlp_endpoint": "",
            }
        )
        apps = {
            n: create_node_app(self.settings.model_copy(update={"node_id": n}))
            for n in self.node_ids
        }
        self.transport = ClusterTransport(apps)
        self.embedder = FakeEmbedder()
        self.llms = {"small": FakeLLM("small"), "large": FakeLLM("large")}
        centroids = np.stack([unit(5000 + i) for i in range(8)])
        self.app = create_gateway_app(
            self.settings,
            embedder=self.embedder,
            clusters=ClusterAssigner(centroids),
            llms=self.llms,
            node_transport=self.transport,
            start_health_checker=False,
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://gateway"
        )

    @property
    def state(self):
        return self.app.state

    async def ask(self, prompt: str, **body) -> dict:
        resp = await self.client.post("/v1/query", json={"prompt": prompt, **body})
        resp.raise_for_status()
        await self.state.pipeline.drain()  # make the write-back visible to the test
        return resp.json()

    def entries(self) -> dict[str, int]:
        return {n: len(self.transport.store(n)) for n in self.node_ids}

    async def health_rounds(self, n: int = 1) -> None:
        for _ in range(n):
            await self.state.health_checker.check_once()

    async def aclose(self) -> None:
        await self.client.aclose()
