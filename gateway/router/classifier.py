"""EmbeddingClassifierRouter (stretch): logistic regression on the embedding we already have."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gateway.router.base import RouteDecision, Router


class EmbeddingClassifierRouter(Router):
    def __init__(self, model_path: str | Path, threshold: float = 0.5):
        import joblib  # only needed when this router is selected

        self.threshold = threshold
        self._clf = joblib.load(model_path)

    def decide(self, prompt: str, vec: np.ndarray | None) -> RouteDecision:
        if vec is None:
            raise ValueError("the classifier router needs the prompt embedding")
        p_hard = float(self._clf.predict_proba(np.asarray(vec).reshape(1, -1))[0][1])
        if p_hard >= self.threshold:
            return RouteDecision(model="large", reason="classifier:hard", score=p_hard)
        return RouteDecision(model="small", reason="classifier:easy", score=p_hard)
