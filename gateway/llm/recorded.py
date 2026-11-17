"""RecordedAnswerClient: replay pre-generated answers so load tests need no live LLM."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from gateway.llm.base import LLMClient, LLMResponse, estimate_tokens

log = logging.getLogger(__name__)


def load_recorded(path: str | Path) -> dict[tuple[str, str], dict]:
    """answers.jsonl -> {(tier, prompt): record}. tier is "small" or "large"."""
    records: dict[tuple[str, str], dict] = {}
    path = Path(path)
    if not path.exists():
        log.warning("%s not found: every recorded lookup will use the placeholder answer", path)
        return records
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records[(rec["model"], rec["prompt"])] = rec
    return records


class RecordedAnswerClient(LLMClient):
    def __init__(
        self,
        tier: str,
        records: dict[tuple[str, str], dict],
        latency_scale: float = 1.0,
        default_latency_ms: float = 1000.0,
    ):
        self.tier = tier
        self.model = f"recorded:{tier}"
        self._records = records
        self.latency_scale = latency_scale
        self.default_latency_ms = default_latency_ms
        self.unrecorded = 0  # prompts with no recorded answer

    async def generate(self, prompt: str) -> LLMResponse:
        rec = self._records.get((self.tier, prompt))
        missing = rec is None
        if rec is None:
            # Keeps a run alive, but is counted: a report run should have zero of these.
            self.unrecorded += 1
            text = f"[no recorded answer for this prompt on the {self.tier} model]"
            rec = {
                "answer": text,
                "input_tokens": estimate_tokens(prompt),
                "output_tokens": estimate_tokens(text),
                "latency_ms": self.default_latency_ms,
            }
        latency_ms = float(rec.get("latency_ms", self.default_latency_ms)) * self.latency_scale
        if latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000.0)
        return LLMResponse(
            text=rec["answer"],
            model=rec.get("model_name", self.model),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
            latency_ms=latency_ms,
            recorded_missing=missing,
        )
