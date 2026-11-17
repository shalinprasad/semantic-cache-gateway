"""Embedder: text -> L2-normalized vector, so cosine similarity is a dot product."""

from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", dim: int = 384):
        # Imported here so cache nodes (which never embed) do not need PyTorch.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        actual = self._model.get_sentence_embedding_dimension()
        if actual != dim:
            raise ValueError(f"{model_name} produces {actual}-dim vectors, config says {dim}")
        self.dim = dim

    @staticmethod
    def set_torch_threads(n: int) -> None:
        """Cap PyTorch's intra-op threads (process-wide). Used by the gateway."""
        import torch

        torch.set_num_threads(n)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)
