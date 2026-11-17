"""CacheNodeClient: thin async httpx client for one cache node."""

from __future__ import annotations

import httpx

from common.schemas import CacheEntry, LookupResult, NodeConfigRequest, NodeStats

ADMIN_TIMEOUT_S = 10.0  # reset / config / hint replay may rebuild an index


class NodeError(RuntimeError):
    """The node did not answer in time or answered with an error."""


class CacheNodeClient:
    def __init__(
        self,
        node_id: str,
        base_url: str,
        timeout_s: float = 0.2,
        client: httpx.AsyncClient | None = None,
    ):
        self.node_id = node_id
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = client or httpx.AsyncClient()

    async def _request(self, method: str, path: str, timeout: float | None = None, **kwargs):
        try:
            resp = await self._client.request(
                method, f"{self.base_url}{path}", timeout=timeout or self.timeout_s, **kwargs
            )
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise NodeError(f"{self.node_id} {method} {path}: {exc!r}") from exc

    async def lookup(self, embedding: list[float], threshold: float, k: int = 1) -> LookupResult:
        data = await self._request(
            "POST", "/lookup", json={"embedding": embedding, "threshold": threshold, "k": k}
        )
        return LookupResult.model_validate(data)

    async def put(
        self, entry: CacheEntry, body: bytes | None = None, timeout: float | None = None
    ) -> None:
        """`body` lets the coordinator serialize an entry once for all replicas."""
        await self._request(
            "POST",
            "/put",
            timeout=timeout,
            content=body or entry.model_dump_json().encode(),
            headers={"content-type": "application/json"},
        )

    async def delete(self, entry_id: str) -> None:
        await self._request("DELETE", f"/entry/{entry_id}")

    async def health(self) -> bool:
        try:
            data = await self._request("GET", "/health")
        except NodeError:
            return False
        return data.get("status") == "ok"

    async def stats(self) -> NodeStats:
        return NodeStats.model_validate(await self._request("GET", "/stats", timeout=1.0))

    async def reset(self) -> None:
        await self._request("POST", "/reset", timeout=ADMIN_TIMEOUT_S)

    async def configure(self, req: NodeConfigRequest) -> dict:
        return await self._request(
            "POST", "/config", timeout=ADMIN_TIMEOUT_S, json=req.model_dump(exclude_none=True)
        )
