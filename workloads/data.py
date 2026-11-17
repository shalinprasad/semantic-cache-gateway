"""Paths and small helpers shared by the offline scripts."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

DATA_DIR = Path("data")


def split_path(split: str, data_dir: Path = DATA_DIR) -> Path:
    """Questions of one split: columns qid, question, group_id."""
    return data_dir / f"quora_{split}.parquet"


def pairs_path(split: str, data_dir: Path = DATA_DIR) -> Path:
    """Labelled pairs of one split: columns qid1, qid2, is_duplicate."""
    return data_dir / f"quora_pairs_{split}.parquet"


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)
