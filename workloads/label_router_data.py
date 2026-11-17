"""Easy/hard labels for the classifier router (stretch).

    python workloads/label_router_data.py          # -> data/router_labels.jsonl

For 500 train questions: answer with both models, then ask the big model once to grade
the small model's answer against its own on a 1-5 scale. hard = 1 if grade <= 3.
Needs live models. Safe to stop and restart.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import pandas as pd

from common.config import get_settings
from gateway.llm import build_live_client
from gateway.llm.base import LLMError
from workloads.data import DATA_DIR, read_jsonl, split_path

JUDGE_PROMPT = """You are grading an answer to a question.

Question: {question}

Reference answer: {reference}

Candidate answer: {candidate}

Grade the candidate against the reference on a 1-5 scale:
5 = as correct and complete as the reference
4 = correct, minor omissions
3 = partly correct or missing important points
2 = mostly wrong or unhelpful
1 = wrong or off topic

Reply with the single digit only."""


def parse_grade(text: str) -> int | None:
    match = re.search(r"[1-5]", text)
    return int(match.group()) if match else None


async def label(args) -> None:
    settings = get_settings()
    train = pd.read_parquet(split_path("train", args.data_dir))
    prompts = train.sample(args.n, random_state=args.seed)["question"].tolist()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["prompt"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [p for p in prompts if p not in done]
    print(f"{len(todo)} prompts to label ({len(done)} already done)")

    small = build_live_client(settings, settings.llm.small)
    large = build_live_client(settings, settings.llm.large)
    with out.open("a", encoding="utf-8") as fh:
        for i, prompt in enumerate(todo, 1):
            try:
                small_out = await small.generate(prompt)
                large_out = await large.generate(prompt)
                verdict = await large.generate(
                    JUDGE_PROMPT.format(
                        question=prompt, reference=large_out.text, candidate=small_out.text
                    )
                )
            except LLMError as exc:
                print(f"  skipped: {exc}")
                continue
            grade = parse_grade(verdict.text)
            if grade is None:
                print(f"  skipped: no grade in {verdict.text[:60]!r}")
                continue
            row = {
                "prompt": prompt, "small_answer": small_out.text, "large_answer": large_out.text,
                "grade": grade, "hard": int(grade <= 3),
            }  # fmt: skip
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}")
    await small.aclose()
    await large.aclose()

    rows = list(read_jsonl(out))
    hard = sum(r["hard"] for r in rows)
    print(f"{len(rows)} labelled prompts in {out}: {hard} hard, {len(rows) - hard} easy")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default=str(DATA_DIR / "router_labels.jsonl"))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--seed", type=int, default=532)
    asyncio.run(label(ap.parse_args()))


if __name__ == "__main__":
    main()
