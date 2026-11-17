"""OpenAICompatibleClient: POST /chat/completions on any OpenAI-compatible API."""

from __future__ import annotations

import time

import httpx

from gateway.llm.base import LLMClient, LLMError, LLMResponse, estimate_tokens


class OpenAICompatibleClient(LLMClient):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 120,
        max_tokens: int = 256,
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url.rstrip("/")  # e.g. https://api.openai.com/v1
        self.model = model
        self.max_tokens = max_tokens
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def generate(self, prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        try:
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"openai-compatible {self.model}: {exc!r}") from exc
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=usage.get("prompt_tokens") or estimate_tokens(prompt),
            output_tokens=usage.get("completion_tokens") or estimate_tokens(text),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
