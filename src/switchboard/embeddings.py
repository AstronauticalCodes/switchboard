import hashlib
import re
from typing import Any, Literal

import numpy as np
import torch


def resolve_torch_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class EmbeddingEncoder:
    def __init__(
        self,
        backend: Literal["sentence_transformers", "hash"] = "sentence_transformers",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 384,
        device: str | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.dim = dim
        self.device = device or resolve_torch_device()
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_embedding_dimension"):
                model_dim = self._model.get_embedding_dimension()
            else:
                model_dim = self._model.get_sentence_embedding_dimension()
            if isinstance(model_dim, int):
                self.dim = model_dim
        return self._model

    def _encode_hash(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", text.lower())
            ngrams = list(tokens)
            for idx in range(len(tokens) - 1):
                ngrams.append(f"{tokens[idx]}_{tokens[idx + 1]}")
            if not ngrams:
                ngrams = [text.lower()]
            for gram in ngrams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
                matrix[row_idx, bucket] += sign
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return (matrix / norms).astype(np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.backend == "hash":
            return self._encode_hash(texts)
        model = self._load_model()
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]
