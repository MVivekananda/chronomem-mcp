"""Local embedding wrapper using fastembed with a pinned model constant."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastembed import TextEmbedding

# Pinned model constant — never silently mix embeddings from different models
# in the same LanceDB table.
EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM: int = 384


@lru_cache(maxsize=1)
def _get_model() -> TextEmbedding:
    """Lazily load and cache the pinned fastembed TextEmbedding model."""
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDING_MODEL)


def _to_float_list(vec: object) -> list[float]:
    values = vec.tolist() if hasattr(vec, "tolist") else list(vec)  # type: ignore[arg-type]
    if len(values) != EMBEDDING_DIM:
        raise ValueError(
            f"Unexpected embedding dimension {len(values)} for {EMBEDDING_MODEL!r} "
            f"(expected {EMBEDDING_DIM})."
        )
    return [float(x) for x in values]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of document texts using the pinned local model."""
    if not texts:
        return []
    model = _get_model()
    return [_to_float_list(vec) for vec in model.embed(texts)]


def embed_query(query: str) -> list[float]:
    """Embed a single search query using the pinned local model."""
    model = _get_model()
    return _to_float_list(next(iter(model.query_embed(query))))
