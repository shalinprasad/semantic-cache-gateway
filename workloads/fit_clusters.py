"""Fit the k-means centroids used for sharding by meaning.

    python workloads/fit_clusters.py                       # -> data/centroids.npy
    python workloads/fit_clusters.py --tune-thresholds     # + data/shard_thresholds.json (stretch)

Prints (and logs to data/fit_clusters.log) the share of test duplicate pairs whose two
questions land in the same cluster: pairs that do not are the boundary misses.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from common.clustering import ClusterAssigner
from common.config import get_settings
from common.embedding import Embedder
from workloads.data import DATA_DIR, pairs_path, split_path


def same_cluster_share(
    embedder: Embedder,
    assigner: ClusterAssigner,
    questions: pd.DataFrame,
    pairs: pd.DataFrame,
    max_pairs: int,
    seed: int,
) -> tuple[float, int]:
    dup = pairs[pairs["is_duplicate"] == 1]
    if len(dup) > max_pairs:
        dup = dup.sample(max_pairs, random_state=seed)
    text = questions.set_index("qid")["question"]
    c1 = assigner.assign_batch(embedder.embed_batch(text.loc[dup["qid1"]].tolist()))
    c2 = assigner.assign_batch(embedder.embed_batch(text.loc[dup["qid2"]].tolist()))
    return float((c1 == c2).mean()), len(dup)


def tune_shard_thresholds(
    embedder: Embedder,
    assigner: ClusterAssigner,
    questions: pd.DataFrame,
    pairs: pd.DataFrame,
    default_tau: float,
    max_wrong_share: float,
    max_pairs: int,
    seed: int,
    min_pairs: int = 30,
) -> dict[int, float]:
    """Per-cluster τ: the lowest τ (0.70..0.98) whose would-be hits on labelled train
    pairs are at most `max_wrong_share` non-duplicates. Dense clusters get a higher τ."""
    if len(pairs) > max_pairs:
        pairs = pairs.sample(max_pairs, random_state=seed)
    text = questions.set_index("qid")["question"]
    v1 = embedder.embed_batch(text.loc[pairs["qid1"]].tolist())
    v2 = embedder.embed_batch(text.loc[pairs["qid2"]].tolist())
    sims = (v1 * v2).sum(axis=1)
    cluster = assigner.assign_batch(v1)
    dup = pairs["is_duplicate"].to_numpy() == 1
    grid = np.round(np.arange(0.70, 0.99, 0.02), 2)

    out: dict[int, float] = {}
    for c in range(assigner.k):
        mask = cluster == c
        if mask.sum() < min_pairs:
            continue  # too few labelled pairs: the global τ applies
        chosen = float(grid[-1])
        for tau in grid:
            hits = mask & (sims >= tau)
            if hits.sum() == 0 or (hits & ~dup).sum() / hits.sum() <= max_wrong_share:
                chosen = float(tau)
                break
        out[c] = chosen
    print(f"per-shard thresholds for {len(out)}/{assigner.k} clusters "
          f"(global default {default_tau}): min {min(out.values()):.2f}, "
          f"median {np.median(list(out.values())):.2f}, max {max(out.values()):.2f}")  # fmt: skip
    return out


def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--sample", type=int, default=50_000, help="train questions to embed")
    ap.add_argument("--k", type=int, default=settings.clusters.k)
    ap.add_argument("--out", type=Path, default=Path(settings.clusters.centroids_path))
    ap.add_argument("--eval-pairs", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=532)
    ap.add_argument("--tune-thresholds", action="store_true")
    ap.add_argument("--max-wrong-share", type=float, default=0.10)
    args = ap.parse_args()

    train = pd.read_parquet(split_path("train", args.data_dir))
    sample = train.sample(min(args.sample, len(train)), random_state=args.seed)
    embedder = Embedder(settings.embedding.model, settings.embedding.dim)

    t0 = time.perf_counter()
    vecs = embedder.embed_batch(sample["question"].tolist())
    print(f"embedded {len(vecs):,} train questions in {time.perf_counter() - t0:.0f}s")

    km = MiniBatchKMeans(n_clusters=args.k, random_state=args.seed, batch_size=4096, n_init=3)
    km.fit(vecs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, km.cluster_centers_.astype(np.float32))
    assigner = ClusterAssigner(km.cluster_centers_)
    sizes = np.bincount(assigner.assign_batch(vecs), minlength=args.k)

    share, n_pairs = same_cluster_share(
        embedder, assigner,
        pd.read_parquet(split_path("test", args.data_dir)),
        pd.read_parquet(pairs_path("test", args.data_dir)),
        args.eval_pairs, args.seed,
    )  # fmt: skip
    line = (
        f"k={args.k} sample={len(vecs)} cluster sizes min/median/max="
        f"{sizes.min()}/{int(np.median(sizes))}/{sizes.max()} | "
        f"test duplicate pairs in the same cluster: {share:.1%} of {n_pairs}"
    )
    print(line)
    with (args.data_dir / "fit_clusters.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    print(f"wrote {args.out}")

    if args.tune_thresholds:
        thresholds = tune_shard_thresholds(
            embedder, assigner, train, pd.read_parquet(pairs_path("train", args.data_dir)),
            settings.cache.threshold, args.max_wrong_share, max_pairs=20_000, seed=args.seed,
        )  # fmt: skip
        path = args.data_dir / "shard_thresholds.json"
        path.write_text(json.dumps({str(k): v for k, v in sorted(thresholds.items())}, indent=1))
        print(f"wrote {path} (enable with CACHE__SHARD_THRESHOLDS_PATH={path})")


if __name__ == "__main__":
    main()
