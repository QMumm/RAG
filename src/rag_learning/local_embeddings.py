"""Small ONNX embedding models that run on the CPU without a model server."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

from .providers import ProviderError, _validate_embeddings


class FastEmbedEmbeddings:
    def __init__(self, model: str):
        self.model = model
        self.fingerprint = f"fastembed::{model}"
        self._model = None
        self._load_lock = Lock()

    def _load(self):
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed import TextEmbedding
            except ImportError:
                raise ProviderError(
                    "Local embeddings require: pip install -e .[local-embeddings]"
                ) from None
            cache = os.getenv("FASTEMBED_CACHE_PATH")
            if not cache:
                user_cache = Path(os.getenv("LOCALAPPDATA", str(Path.home() / ".cache")))
                cache = str(user_cache / "rag-learning" / "fastembed")
            try:
                self._model = TextEmbedding(
                    model_name=self.model, cache_dir=cache,
                    threads=min(4, os.cpu_count() or 1),
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                raise ProviderError(
                    "Local embedding model could not be loaded. "
                    "Check the model name, cache and first-download connectivity."
                ) from None
            return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            vectors = [vector.tolist() for vector in model.embed(list(texts), batch_size=32)]
            return _validate_embeddings(
                vectors, len(texts), "Local embedding count does not match the inputs",
            )
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("Local embedding calculation failed") from None
