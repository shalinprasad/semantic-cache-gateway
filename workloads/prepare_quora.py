"""Download Quora Question Pairs, build duplicate groups, split 80/20 by group.

    python workloads/prepare_quora.py            # -> data/quora_{train,test}.parquet
                                                 #    data/quora_pairs_{train,test}.parquet

Groups (not pairs) are split, so no paraphrase leaks from train into test.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from workloads.data import DATA_DIR, UnionFind, pairs_path, split_path

# GLUE release of QQP. Only train and validation carry labels (about 404k pairs together).
QQP_URLS = [
    "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qqp/train-00000-of-00001.parquet",
    "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qqp/validation-00000-of-00001.parquet",
]


def download(raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for url in QQP_URLS:
        dest = raw_dir / ("qqp_" + url.rsplit("/", 1)[1])
        if not dest.exists():
            print(f"downloading {url}")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
        paths.append(dest)
    return paths


def load_pairs(paths: list[Path]) -> pd.DataFrame:
    """One frame with columns question1, question2, is_duplicate from parquet/TSV/CSV files."""
    frames = []
    for path in paths:
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
        df = df.rename(columns={"label": "is_duplicate"})
        frames.append(df[["question1", "question2", "is_duplicate"]])
    pairs = pd.concat(frames, ignore_index=True).dropna()
    pairs["question1"] = pairs["question1"].astype(str).str.strip()
    pairs["question2"] = pairs["question2"].astype(str).str.strip()
    pairs = pairs[(pairs["question1"] != "") & (pairs["question2"] != "")]
    pairs = pairs[pairs["is_duplicate"].isin([0, 1])]
    pairs["is_duplicate"] = pairs["is_duplicate"].astype(int)
    return pairs.reset_index(drop=True)


def build_groups(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(questions[qid, question, group_id], pairs[qid1, qid2, is_duplicate]).

    A question's id is its position among the distinct question texts. Groups are the
    connected components of the is_duplicate = 1 graph (union-find).
    """
    texts = pd.unique(pd.concat([pairs["question1"], pairs["question2"]], ignore_index=True))
    qid_of = {text: i for i, text in enumerate(texts)}
    qid1 = pairs["question1"].map(qid_of).to_numpy()
    qid2 = pairs["question2"].map(qid_of).to_numpy()
    dup = pairs["is_duplicate"].to_numpy()

    uf = UnionFind(len(texts))
    for a, b in zip(qid1[dup == 1].tolist(), qid2[dup == 1].tolist(), strict=True):
        uf.union(a, b)
    roots = np.fromiter((uf.find(i) for i in range(len(texts))), dtype=np.int64, count=len(texts))
    _, group_id = np.unique(roots, return_inverse=True)

    questions = pd.DataFrame(
        {"qid": np.arange(len(texts)), "question": texts, "group_id": group_id}
    )
    id_pairs = pd.DataFrame({"qid1": qid1, "qid2": qid2, "is_duplicate": dup})
    id_pairs = id_pairs[id_pairs["qid1"] != id_pairs["qid2"]].drop_duplicates(["qid1", "qid2"])
    return questions, id_pairs.reset_index(drop=True)


def split_by_group(
    questions: pd.DataFrame, pairs: pd.DataFrame, test_share: float = 0.2, seed: int = 532
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """80/20 split of the groups. A pair is kept only if both questions share a split."""
    groups = questions["group_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    test_groups = set(groups[: int(len(groups) * test_share)].tolist())

    in_test = questions["group_id"].isin(test_groups)
    q_split = dict(zip(questions["qid"], np.where(in_test, "test", "train"), strict=True))
    s1, s2 = pairs["qid1"].map(q_split), pairs["qid2"].map(q_split)
    out = {}
    for split, mask in (("train", ~in_test), ("test", in_test)):
        out[split] = (
            questions[mask].reset_index(drop=True),
            pairs[(s1 == split) & (s2 == split)].reset_index(drop=True),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", nargs="*", type=Path, help="local QQP files instead of downloading")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=532)
    args = ap.parse_args()

    paths = args.input or download(args.data_dir / "raw")
    pairs = load_pairs(paths)
    questions, id_pairs = build_groups(pairs)
    splits = split_by_group(questions, id_pairs, args.test_share, args.seed)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    for split, (qs, ps) in splits.items():
        qs.to_parquet(split_path(split, args.data_dir), index=False)
        ps.to_parquet(pairs_path(split, args.data_dir), index=False)
        multi = (qs.groupby("group_id").size() > 1).sum()
        print(
            f"{split}: {len(qs):,} questions, {qs['group_id'].nunique():,} groups "
            f"({multi:,} with paraphrases), {len(ps):,} pairs "
            f"({int(ps['is_duplicate'].sum()):,} duplicate)"
        )

    overlap = set(splits["train"][0]["group_id"]) & set(splits["test"][0]["group_id"])
    assert not overlap, "a group_id appears in both splits"
    print("no group_id appears in both splits")


if __name__ == "__main__":
    main()
