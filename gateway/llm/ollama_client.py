"""OllamaClient: POST /api/generate on an Ollama server."""

from __future__ import annotations

import time

import httpx

from gateway.llm.base import LLMClient, LLMError, LLMResponse, estimate_tokens


class OllamaClient(LLMClient):
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120,
        max_tokens: int = 256,
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def generate(self, prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        try:
            resp = await self._client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": self.max_tokens},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["response"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(f"ollama {self.model}: {exc!r}") from exc
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=data.get("prompt_eval_count") or estimate_tokens(prompt),
            output_tokens=data.get("eval_count") or estimate_tokens(text),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
