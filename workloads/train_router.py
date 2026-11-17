"""Train the classifier router (stretch) on the embeddings of labelled prompts.

    python workloads/train_router.py               # data/router_labels.jsonl -> data/router.joblib

Holds out 20% and reports accuracy and the share of traffic sent to the big model.
Enable with ROUTER__TYPE=classifier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from common.config import get_settings
from workloads.data import DATA_DIR, read_jsonl


def train(vecs: np.ndarray, hard: np.ndarray, threshold: float = 0.5, seed: int = 532):
    """(classifier fitted on the train part, report dict from the 20% hold-out)."""
    x_train, x_test, y_train, y_test = train_test_split(
        vecs, hard, test_size=0.2, random_state=seed, stratify=hard
    )
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(x_train, y_train)
    pred = (clf.predict_proba(x_test)[:, 1] >= threshold).astype(int)
    report = {
        "train_size": int(len(y_train)),
        "holdout_size": int(len(y_test)),
        "holdout_accuracy": float(accuracy_score(y_test, pred)),
        "share_sent_to_large": float(pred.mean()),
        "share_labelled_hard": float(np.mean(hard)),
        "threshold": threshold,
    }
    return clf, report


def main() -> None:
    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", default=str(DATA_DIR / "router_labels.jsonl"))
    ap.add_argument("--out", default=settings.router.model_path)
    ap.add_argument("--seed", type=int, default=532)
    args = ap.parse_args()

    rows = list(read_jsonl(args.labels))
    hard = np.array([r["hard"] for r in rows])
    if len(set(hard.tolist())) < 2:
        raise SystemExit("labels contain a single class: nothing to train")

    from common.embedding import Embedder

    embedder = Embedder(settings.embedding.model, settings.embedding.dim)
    vecs = embedder.embed_batch([r["prompt"] for r in rows])
    clf, report = train(vecs, hard, settings.router.threshold, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(
        f"hold-out accuracy: {report['holdout_accuracy']:.1%} on {report['holdout_size']} prompts"
    )
    print(f"share of traffic sent to the big model: {report['share_sent_to_large']:.1%}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
