"""Hybrid retrieval (dense vector + BM25 FTS with RRF reranking) and exact turn drill-down."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from lancedb.rerankers import RRFReranker

from agent_mem.embedder import embed_query
from agent_mem.store import ensure_fts_index, escape_sql_literal, open_table_if_exists
from agent_mem.temporal import (
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_SIMILARITY_THRESHOLD,
    apply_temporal_decay,
    flag_superseded as apply_supersession_flags,
    normalize_file_path,
)

_RESULT_COLUMNS: list[str] = [
    "chunk_id",
    "source_agent",
    "session_id",
    "turn_index",
    "timestamp",
    "role",
    "text",
    "file_paths",
]

_REF_COLUMNS: list[str] = [
    "chunk_id",
    "session_id",
    "turn_index",
    "timestamp",
    "file_paths",
    "vector",
]


def _has_text_fts_index(table: Any) -> bool:
    try:
        indices = table.list_indices()
    except Exception:
        return False
    for idx in indices:
        cols = getattr(idx, "columns", None)
        idx_type = str(getattr(idx, "index_type", "")).upper()
        if isinstance(idx, dict):
            cols = idx.get("columns")
            idx_type = str(idx.get("index_type", "")).upper()
        if cols and "text" in cols and "FTS" in idx_type:
            return True
    return False


def _fetch_newer_reference_turns(
    table: Any,
    hits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Load metadata for newer turns in the table sharing normalized file paths with `hits`."""
    target_paths = {
        normalize_file_path(p)
        for hit in hits
        for p in (hit.get("file_paths") or [])
        if isinstance(p, str) and p.strip()
    }
    if not target_paths:
        return []

    earliest_prefix = min(str(hit.get("timestamp", ""))[:19] for hit in hits)
    predicate = f"timestamp >= '{escape_sql_literal(earliest_prefix)}'"
    rows = table.search().where(predicate).select(_REF_COLUMNS).to_list()

    refs: list[dict[str, Any]] = []
    for row in rows:
        row_paths = list(row.get("file_paths") or [])
        if any(normalize_file_path(p) in target_paths for p in row_paths if isinstance(p, str)):
            refs.append(
                {
                    "chunk_id": row["chunk_id"],
                    "session_id": row["session_id"],
                    "turn_index": int(row["turn_index"]),
                    "timestamp": row["timestamp"],
                    "file_paths": row_paths,
                    "vector": row.get("vector"),
                }
            )
    return refs


def recall(
    query: str,
    top_k: int = 10,
    source_agent: str | None = None,
    *,
    temporal_decay: bool = True,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    flag_superseded: bool = True,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    now: datetime | None = None,
    db_dir: str | Path | None = None,
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> list[dict[str, Any]]:
    """Run hybrid dense vector + BM25 FTS search with optional temporal decay and supersession."""
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    table = open_table_if_exists(db_dir)
    if table is None or table.count_rows() == 0:
        return []

    if not _has_text_fts_index(table):
        ensure_fts_index(table, replace=True)

    fn = embed_query_fn or embed_query
    query_vector = fn(cleaned_query)

    fetch_k = top_k * 3 if (temporal_decay or flag_superseded) else top_k
    builder = (
        table.search(query_type="hybrid")
        .vector(query_vector)
        .text(cleaned_query)
        .rerank(RRFReranker(return_score="relevance"))
        .limit(fetch_k)
    )
    if source_agent is not None:
        builder = builder.where(
            f"source_agent = '{escape_sql_literal(source_agent)}'",
            prefilter=True,
        )

    rows = builder.to_list()
    results: list[dict[str, Any]] = []
    for row in rows:
        raw_score = row.get("_relevance_score")
        if raw_score is None:
            raw_score = row.get("_score", 0.0)
        score_val = float(raw_score)
        results.append(
            {
                "chunk_id": row["chunk_id"],
                "source_agent": row["source_agent"],
                "session_id": row["session_id"],
                "turn_index": int(row["turn_index"]),
                "timestamp": row["timestamp"],
                "role": row["role"],
                "text": row["text"],
                "file_paths": list(row["file_paths"] or []),
                "score": score_val,
                "raw_score": score_val,
                "final_score": score_val,
                "vector": row.get("vector"),
            }
        )

    if temporal_decay:
        results = apply_temporal_decay(results, now=now, half_life_days=half_life_days)

    if flag_superseded:
        refs = _fetch_newer_reference_turns(table, results)
        results = apply_supersession_flags(
            results,
            reference_turns=refs,
            similarity_threshold=similarity_threshold,
        )

    for item in results:
        item.pop("vector", None)

    return results[:top_k]


def get_turns(
    session_id: str,
    start_turn: int,
    end_turn: int,
    *,
    db_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return verbatim turns in `[start_turn, end_turn]` ordered by `turn_index`."""
    if not session_id or end_turn < start_turn:
        return []

    table = open_table_if_exists(db_dir)
    if table is None or table.count_rows() == 0:
        return []

    predicate = (
        f"session_id = '{escape_sql_literal(session_id)}' "
        f"AND turn_index >= {int(start_turn)} "
        f"AND turn_index <= {int(end_turn)}"
    )
    rows = table.search().where(predicate).select(_RESULT_COLUMNS).to_list()
    rows.sort(key=lambda row: int(row["turn_index"]))
    return [
        {
            "chunk_id": row["chunk_id"],
            "source_agent": row["source_agent"],
            "session_id": row["session_id"],
            "turn_index": int(row["turn_index"]),
            "timestamp": row["timestamp"],
            "role": row["role"],
            "text": row["text"],
            "file_paths": list(row["file_paths"] or []),
        }
        for row in rows
    ]
