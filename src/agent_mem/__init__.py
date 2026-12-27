"""agent-mem-mcp: local-first cross-agent shared memory ingestion, storage, and retrieval."""

from agent_mem.embedder import EMBEDDING_DIM, EMBEDDING_MODEL, embed_query, embed_texts
from agent_mem.models import MemoryChunk, compute_chunk_id, extract_file_paths
from agent_mem.redactor import redact_text
from agent_mem.retriever import get_turns, recall
from agent_mem.store import TABLE_NAME, resolve_store_dir, upsert_chunks
from agent_mem.temporal import (
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_SIMILARITY_THRESHOLD,
    apply_temporal_decay,
    cosine_similarity,
    flag_superseded,
    normalize_file_path,
)

__all__ = [
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "EMBEDDING_DIM",
    "EMBEDDING_MODEL",
    "MemoryChunk",
    "TABLE_NAME",
    "apply_temporal_decay",
    "compute_chunk_id",
    "cosine_similarity",
    "embed_query",
    "embed_texts",
    "extract_file_paths",
    "flag_superseded",
    "get_turns",
    "normalize_file_path",
    "recall",
    "redact_text",
    "resolve_store_dir",
    "upsert_chunks",
]
