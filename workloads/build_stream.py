"""Build a Zipf-skewed query stream from the Quora test split.

    python workloads/build_stream.py --name default            # -> data/stream_default.jsonl
    python workloads/build_stream.py --name zipf14 --zipf 1.4 --n 20000

Each line: {"seq": 1, "prompt": "...", "group_id": 812, "kind": "paraphrase"}.
Kinds: exact (same text seen before), paraphrase (another question of a seen group),
near_miss (the is_duplicate = 0 partner of a seen question; must miss), new (unseen group).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import get_settings
from workloads.data import DATA_DIR, pairs_path, split_path, write_jsonl

KINDS = ("exact", "paraphrase", "near_miss", "new")
ZIPF_TRIES = 50


class Pool:
    """A set with O(1) add, remove and random choice."""

    def __init__(self):
        self.items: list[int] = []
        self.pos: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, x: int) -> bool:
        return x in self.pos

    def add(self, x: int) -> None:
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def remove(self, x: int) -> None:
        i = self.pos.pop(x, None)
        if i is None:
            return
        last = self.items.pop()
        if i < len(self.items):
            self.items[i] = last
            self.pos[last] = i

    def choice(self, rng: np.random.Generator) -> int:
        return self.items[int(rng.integers(len(self.items)))]


class StreamBuilder:
    def __init__(
        self, questions: pd.DataFrame, pairs: pd.DataFrame, zipf_s: float = 1.0, seed: int = 532
    ):
        self.rng = np.random.default_rng(seed)
        self.text = dict(zip(questions["qid"], questions["question"], strict=True))
        self.group_of = dict(zip(questions["qid"], questions["group_id"], strict=True))

        members: dict[int, list[int]] = defaultdict(list)
        for qid, gid in self.group_of.items():
            members[gid].append(qid)
        self.unseen = {g: list(self.rng.permutation(qs)) for g, qs in members.items()}
        self.seen: dict[int, list[int]] = defaultdict(list)

        # Non-duplicate partners across groups: the near-miss candidates.
        self.partners: dict[int, list[int]] = defaultdict(list)
        non_dup = pairs[pairs["is_duplicate"] == 0]
        for a, b in zip(non_dup["qid1"].tolist(), non_dup["qid2"].tolist(), strict=True):
            if self.group_of[a] != self.group_of[b]:
                self.partners[a].append(b)
                self.partners[b].append(a)

        # Popularity rank: bigger groups first (popular questions have more paraphrases),
        # random order within a size. Zipf weight = 1 / rank^s.
        gids = np.array(list(members))
        sizes = np.array([len(members[g]) for g in gids])
        order = np.lexsort((self.rng.random(len(gids)), -sizes))
        self.ranked = gids[order]
        weights = 1.0 / np.arange(1, len(gids) + 1) ** zipf_s
        self.p = weights / weights.sum()
        self._draws: list[int] = []
        self._next_rank = 0  # fallback pointer for "next unseen group by rank"

        self.seen_groups = Pool()
        self.para_ready = Pool()  # seen groups that still have an unseen member
        self.nm_ready: list[tuple[int, int]] = []  # (seen qid, unseen non-dup partner)
        # Unseen groups that can feed a starved kind later.
        self._multi = [g for g in self.ranked if len(members[g]) > 1]
        self._with_partner = [q for q in self.partners if self.partners[q]]
        self.rng.shuffle(self._with_partner)

    # ---- helpers ----------------------------------------------------------

    def _zipf_group(self) -> int:
        if not self._draws:
            self._draws = self.rng.choice(self.ranked, size=4096, p=self.p).tolist()
        return self._draws.pop()

    def _mark_seen(self, qid: int) -> None:
        gid = self.group_of[qid]
        self.unseen[gid].remove(qid)
        self.seen[gid].append(qid)
        self.seen_groups.add(gid)
        if self.unseen[gid]:
            self.para_ready.add(gid)
        else:
            self.para_ready.remove(gid)
        for partner in self.partners.get(qid, ()):
            if partner in self.unseen[self.group_of[partner]]:
                self.nm_ready.append((qid, partner))

    def _row(self, qid: int, kind: str, **extra) -> dict:
        return {
            "prompt": self.text[qid],
            "group_id": int(self.group_of[qid]),
            "kind": kind,
            **extra,
        }

    # ---- one query of each kind (None if that kind is not possible now) ----

    def new(self, starved: str | None = None) -> dict | None:
        qid = None
        if starved == "near_miss":
            # Introduce a question that has a non-duplicate partner, so a near miss can follow.
            while self._with_partner and qid is None:
                cand = self._with_partner.pop()
                if self.group_of[cand] not in self.seen_groups:
                    qid = cand
        elif starved == "paraphrase":
            while self._multi and qid is None:
                gid = self._multi.pop(0)
                if gid not in self.seen_groups:
                    qid = self.unseen[gid][0]
        if qid is None:
            gid = None
            for _ in range(ZIPF_TRIES):
                cand = self._zipf_group()
                if cand not in self.seen_groups:
                    gid = cand
                    break
            while gid is None and self._next_rank < len(self.ranked):
                cand = self.ranked[self._next_rank]
                self._next_rank += 1
                if cand not in self.seen_groups:
                    gid = cand
            if gid is None:
                return None  # every group has been seen
            qid = self.unseen[gid][0]
        self._mark_seen(qid)
        return self._row(qid, "new")

    def exact(self) -> dict | None:
        if not len(self.seen_groups):
            return None
        gid = next(
            (g for g in (self._zipf_group() for _ in range(ZIPF_TRIES)) if g in self.seen_groups),
            None,
        )
        if gid is None:
            gid = self.seen_groups.choice(self.rng)
        qid = self.seen[gid][int(self.rng.integers(len(self.seen[gid])))]
        return self._row(qid, "exact")

    def paraphrase(self) -> dict | None:
        if not len(self.para_ready):
            return None
        gid = next(
            (g for g in (self._zipf_group() for _ in range(ZIPF_TRIES)) if g in self.para_ready),
            None,
        )
        if gid is None:
            gid = self.para_ready.choice(self.rng)
        qid = self.unseen[gid][0]
        self._mark_seen(qid)
        return self._row(qid, "paraphrase")

    def near_miss(self) -> dict | None:
        while self.nm_ready:
            i = int(self.rng.integers(len(self.nm_ready)))
            self.nm_ready[i], self.nm_ready[-1] = self.nm_ready[-1], self.nm_ready[i]
            seen_qid, partner = self.nm_ready.pop()
            if partner in self.unseen[self.group_of[partner]]:
                self._mark_seen(partner)
                return self._row(
                    partner, "near_miss",
                    ref_prompt=self.text[seen_qid], ref_group_id=int(self.group_of[seen_qid]),
                )  # fmt: skip
        return None

    # ---- the stream -------------------------------------------------------

    def build(self, n: int, shares: dict[str, float]) -> list[dict]:
        total = sum(shares.get(k, 0.0) for k in KINDS)
        target = np.array([shares.get(k, 0.0) / total for k in KINDS])
        counts = np.zeros(len(KINDS))
        rows: list[dict] = []
        for i in range(n):
            # Favour the kinds that are behind their target share.
            deficit = np.maximum(target * (i + 1) - counts, 0.0)
            weights = deficit if deficit.sum() > 0 else target
            row = None
            for k in self.rng.choice(len(KINDS), size=len(KINDS), replace=False,
                                     p=(weights + 1e-9) / (weights + 1e-9).sum()):  # fmt: skip
                kind = KINDS[k]
                row = self.new() if kind == "new" else getattr(self, kind)()
                if row is None and kind in ("paraphrase", "near_miss"):
                    row = self.new(starved=kind)  # seed a group this kind can use next
                if row is not None:
                    break
            if row is None:
                break  # the split is exhausted
            counts[KINDS.index(row["kind"])] += 1
            rows.append({"seq": i + 1, **row})
        return rows


def kind_shares(rows: list[dict]) -> dict[str, float]:
    counts = Counter(r["kind"] for r in rows)
    return {k: counts.get(k, 0) / max(len(rows), 1) for k in KINDS}


def parse_shares(text: str) -> dict[str, float]:
    return {k.strip(): float(v) for k, v in (item.split("=") for item in text.split(","))}


def main() -> None:
    cfg = get_settings().stream
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="default")
    ap.add_argument("--n", type=int, default=cfg.queries)
    ap.add_argument("--zipf", type=float, default=cfg.zipf_s)
    ap.add_argument("--shares", type=parse_shares, default=cfg.shares,
                    help="e.g. exact=0.2,paraphrase=0.4,near_miss=0.15,new=0.25")  # fmt: skip
    ap.add_argument("--seed", type=int, default=532)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    builder = StreamBuilder(
        pd.read_parquet(split_path("test", args.data_dir)),
        pd.read_parquet(pairs_path("test", args.data_dir)),
        zipf_s=args.zipf, seed=args.seed,
    )  # fmt: skip
    rows = builder.build(args.n, args.shares)
    out = args.data_dir / f"stream_{args.name}.jsonl"
    write_jsonl(out, rows)

    total = sum(args.shares.values())
    actual = kind_shares(rows)
    print(f"wrote {len(rows):,} queries to {out} (zipf s={args.zipf})")
    for kind in KINDS:
        want = args.shares.get(kind, 0.0) / total
        flag = "" if abs(actual[kind] - want) <= 0.02 else "  <-- off target by more than 2%"
        print(f"  {kind:<10} {actual[kind]:6.1%} (target {want:.0%}){flag}")
    print(f"  distinct prompts: {len({r['prompt'] for r in rows}):,}")


if __name__ == "__main__":
    main()
