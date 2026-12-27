"""Local LanceDB storage layer with pinned embedding model and idempotent upsert."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import lancedb
from lancedb.index import FTS
import pyarrow as pa

from agent_mem.embedder import EMBEDDING_DIM, EMBEDDING_MODEL, embed_texts
from agent_mem.models import MemoryChunk

DEFAULT_STORE_DIR: Path = Path.home() / ".agent-mem" / "lancedb"
DB_PATH_ENV: str = "AGENT_MEM_DB_PATH"
STORE_DIR_ENV: str = "AGENT_MEM_LANCEDB_DIR"
TABLE_NAME: str = "memory_chunks"
_MODEL_META_KEY: bytes = b"embedding_model"
_EXISTING_ID_BATCH_SIZE: int = 500


def resolve_store_dir(db_dir: str | Path | None = None) -> Path:
    """Resolve LanceDB path from explicit arg, AGENT_MEM_DB_PATH / AGENT_MEM_LANCEDB_DIR, or default."""
    if db_dir is not None:
        return Path(db_dir)
    for env_var in (DB_PATH_ENV, STORE_DIR_ENV):
        env_dir = os.environ.get(env_var)
        if env_dir:
            return Path(env_dir)
    return DEFAULT_STORE_DIR


def escape_sql_literal(value: str) -> str:
    """Escape single quotes for LanceDB SQL filter predicates."""
    return value.replace("'", "''")


def build_schema(embedding_dim: int = EMBEDDING_DIM) -> pa.Schema:
    """Return the Arrow schema for `memory_chunks`, pinning the embedding model metadata."""
    return pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("source_agent", pa.string()),
            pa.field("session_id", pa.string()),
            pa.field("turn_index", pa.int32()),
            pa.field("timestamp", pa.string()),
            pa.field("role", pa.string()),
            pa.field("text", pa.string()),
            pa.field("file_paths", pa.list_(pa.string())),
            pa.field("vector", pa.list_(pa.float32(), embedding_dim)),
        ],
        metadata={_MODEL_META_KEY: EMBEDDING_MODEL.encode("utf-8")},
    )


def connect_store(db_dir: str | Path | None = None) -> lancedb.DBConnection:
    """Connect to the local LanceDB directory, creating it if missing."""
    path = resolve_store_dir(db_dir)
    path.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(path))


def verify_model_pin(table: lancedb.table.Table) -> None:
    """Guard against mixing embeddings from different models in the same table."""
    meta = table.schema.metadata or {}
    stored = meta.get(_MODEL_META_KEY)
    if stored is not None:
        stored_name = stored.decode("utf-8") if isinstance(stored, bytes) else str(stored)
        if stored_name != EMBEDDING_MODEL:
            raise ValueError(
                f"Embedding model mismatch in table {TABLE_NAME!r}: "
                f"table pinned to {stored_name!r}, code pinned to {EMBEDDING_MODEL!r}."
            )


def _table_exists(db: lancedb.DBConnection, name: str = TABLE_NAME) -> bool:
    result = db.list_tables()
    names = result.tables if hasattr(result, "tables") else list(result)
    return name in names


def open_table_if_exists(db_dir: str | Path | None = None) -> lancedb.table.Table | None:
    """Open `memory_chunks` if it exists (verifying pinned model), otherwise return None."""
    path = resolve_store_dir(db_dir)
    if not path.exists():
        return None
    db = lancedb.connect(str(path))
    if not _table_exists(db, TABLE_NAME):
        return None
    table = db.open_table(TABLE_NAME)
    verify_model_pin(table)
    return table


def open_or_create_table(db_dir: str | Path | None = None) -> lancedb.table.Table:
    """Open `memory_chunks` or create an empty table with the pinned Arrow schema."""
    db = connect_store(db_dir)
    if _table_exists(db, TABLE_NAME):
        table = db.open_table(TABLE_NAME)
        verify_model_pin(table)
        return table
    return db.create_table(TABLE_NAME, schema=build_schema())


def ensure_fts_index(table: lancedb.table.Table, *, replace: bool = True) -> bool:
    """Create or rebuild the LanceDB BM25 full-text search index on `text`."""
    if table.count_rows() == 0:
        return False
    table.create_index("text", config=FTS(), replace=replace)
    return True


def _get_existing_chunk_ids(
    table: lancedb.table.Table,
    candidate_ids: list[str],
) -> set[str]:
    """Return subset of `candidate_ids` already present in `table` without reading vectors."""
    if not candidate_ids or table.count_rows() == 0:
        return set()

    existing: set[str] = set()
    for i in range(0, len(candidate_ids), _EXISTING_ID_BATCH_SIZE):
        batch = candidate_ids[i : i + _EXISTING_ID_BATCH_SIZE]
        in_clause = ", ".join(f"'{escape_sql_literal(cid)}'" for cid in batch)
        arrow_tbl = (
            table.search()
            .where(f"chunk_id IN ({in_clause})")
            .select(["chunk_id"])
            .limit(len(batch))
            .to_arrow()
        )
        if arrow_tbl.num_rows:
            existing.update(arrow_tbl.column("chunk_id").to_pylist())
    return existing


def _chunks_to_arrow(
    chunks: list[MemoryChunk],
    vectors: list[list[float]],
) -> pa.Table:
    schema = build_schema()
    return pa.Table.from_pydict(
        {
            "chunk_id": [c.chunk_id for c in chunks],
            "source_agent": [c.source_agent for c in chunks],
            "session_id": [c.session_id for c in chunks],
            "turn_index": [c.turn_index for c in chunks],
            "timestamp": [c.timestamp for c in chunks],
            "role": [c.role for c in chunks],
            "text": [c.text for c in chunks],
            "file_paths": [c.file_paths for c in chunks],
            "vector": vectors,
        },
        schema=schema,
    )


def upsert_chunks(
    chunks: list[MemoryChunk],
    *,
    db_dir: str | Path | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, int]:
    """Idempotently index new `MemoryChunk` records, skipping already-indexed `chunk_id`s.

    Only new chunks are embedded so re-indexing unchanged transcripts is zero-cost.
    Returns `{"added": <int>, "skipped": <int>}`.
    """
    table = open_or_create_table(db_dir)
    if not chunks:
        return {"added": 0, "skipped": 0}

    # Deduplicate within the incoming batch first while preserving order.
    deduped: list[MemoryChunk] = []
    seen_in_batch: set[str] = set()
    skipped = 0
    for chunk in chunks:
        if chunk.chunk_id in seen_in_batch:
            skipped += 1
            continue
        seen_in_batch.add(chunk.chunk_id)
        deduped.append(chunk)

    existing_ids = _get_existing_chunk_ids(table, [c.chunk_id for c in deduped])
    new_chunks: list[MemoryChunk] = []
    for chunk in deduped:
        if chunk.chunk_id in existing_ids:
            skipped += 1
        else:
            new_chunks.append(chunk)

    if not new_chunks:
        return {"added": 0, "skipped": skipped}

    fn = embed_fn or embed_texts
    vectors = fn([c.text for c in new_chunks])
    if len(vectors) != len(new_chunks):
        raise ValueError(
            f"Embedder returned {len(vectors)} vectors for {len(new_chunks)} chunks."
        )

    table.add(_chunks_to_arrow(new_chunks, vectors))
    ensure_fts_index(table, replace=True)
    return {"added": len(new_chunks), "skipped": skipped}
