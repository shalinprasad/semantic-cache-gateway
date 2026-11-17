"""Pre-generate one answer per distinct stream prompt with both models.

    python workloads/record_answers.py                      # every data/stream_*.jsonl, both models
    python workloads/record_answers.py --synthetic          # no LLM: placeholder answers (dry runs)

Appends {prompt, model, model_name, answer, input_tokens, output_tokens, latency_ms} to
data/answers.jsonl. Safe to stop and restart: prompts already recorded are skipped.
RecordedAnswerClient replays these so load tests run thousands of misses without live calls.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import zlib
from pathlib import Path

from common.config import get_settings
from gateway.llm import build_live_client
from gateway.llm.base import LLMError, estimate_tokens
from workloads.data import read_jsonl

# Latency model for --synthetic only: fixed overhead + per-output-token time, in ms.
SYNTHETIC = {"small": (150.0, 12.0, 40, 120), "large": (400.0, 30.0, 80, 250)}


def synthetic_record(prompt: str, tier: str) -> dict:
    """Deterministic placeholder. NOT a model answer: never use it for reported numbers."""
    base_ms, per_token_ms, lo, hi = SYNTHETIC[tier]
    out_tokens = lo + zlib.crc32(f"{tier}:{prompt}".encode()) % (hi - lo)
    return {
        "prompt": prompt,
        "model": tier,
        "model_name": f"synthetic-{tier}",
        "answer": f"[synthetic {tier} answer] {prompt}",
        "input_tokens": estimate_tokens(prompt),
        "output_tokens": out_tokens,
        "latency_ms": round(base_ms + per_token_ms * out_tokens, 1),
        "synthetic": True,
    }


def distinct_prompts(stream_paths: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for path in stream_paths:
        for row in read_jsonl(path):
            seen.setdefault(row["prompt"])
    return list(seen)


async def record(args) -> None:
    settings = get_settings()
    streams = args.streams or sorted(glob.glob("data/stream_*.jsonl"))
    if not streams:
        raise SystemExit("no streams found: run workloads/build_stream.py first")
    prompts = distinct_prompts(streams)
    if args.limit:
        prompts = prompts[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["model"], r["prompt"]) for r in read_jsonl(out)} if out.exists() else set()
    todo = [(tier, p) for tier in args.models for p in prompts if (tier, p) not in done]
    print(f"{len(prompts):,} distinct prompts from {len(streams)} stream(s); "
          f"{len(todo):,} answers to record, {len(done):,} already in {out}")  # fmt: skip
    if not todo:
        return

    clients = {}
    if not args.synthetic:
        specs = {"small": settings.llm.small, "large": settings.llm.large}
        clients = {tier: build_live_client(settings, specs[tier]) for tier in args.models}

    queue: asyncio.Queue = asyncio.Queue()
    for item in todo:
        queue.put_nowait(item)
    written = failed = 0

    with out.open("a", encoding="utf-8") as fh:

        async def worker() -> None:
            nonlocal written, failed
            while True:
                try:
                    tier, prompt = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if args.synthetic:
                    rec = synthetic_record(prompt, tier)
                else:
                    try:
                        resp = await clients[tier].generate(prompt)
                    except LLMError as exc:
                        failed += 1
                        print(f"  failed ({tier}): {exc}")
                        continue
                    rec = {
                        "prompt": prompt, "model": tier, "model_name": resp.model,
                        "answer": resp.text, "input_tokens": resp.input_tokens,
                        "output_tokens": resp.output_tokens,
                        "latency_ms": round(resp.latency_ms, 1),
                    }  # fmt: skip
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                written += 1
                if written % 200 == 0:
                    print(f"  {written:,}/{len(todo):,}")

        await asyncio.gather(*(worker() for _ in range(args.concurrency)))

    for client in clients.values():
        await client.aclose()
    print(f"recorded {written:,} answers ({failed:,} failed) -> {out}")
    if failed:
        print("re-run the same command to retry the failed prompts")


def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--streams", nargs="*", help="stream files (default: data/stream_*.jsonl)")
    ap.add_argument("--out", default=settings.llm.recorded_path)
    ap.add_argument("--models", nargs="+", choices=["small", "large"], default=["small", "large"])
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts")
    ap.add_argument("--synthetic", action="store_true",
                    help="write placeholder answers without calling an LLM (pipeline dry runs)")  # fmt: skip
    asyncio.run(record(ap.parse_args()))


if __name__ == "__main__":
    main()
