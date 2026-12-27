"""FastMCP stdio server exposing shared cross-agent memory tools.

Never writes anything outside the MCP protocol to stdout; all logging goes to stderr.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from mcp.server.fastmcp import FastMCP

from agent_mem.index_and_query import _load_local_chunks
from agent_mem.parsers.antigravity import DEFAULT_ANTIGRAVITY_DB
from agent_mem.retriever import get_turns as _get_turns
from agent_mem.retriever import recall as _recall
from agent_mem.store import resolve_store_dir, upsert_chunks

logger = logging.getLogger("agent_mem.mcp_server")

AUTO_INGEST_TTL_ENV: str = "AGENT_MEM_AUTO_INGEST_TTL"
DEFAULT_AUTO_INGEST_TTL: float = 60.0

_ingest_lock = threading.Lock()
_last_ingest_ts: float | None = None


def _get_auto_ingest_ttl() -> float:
    raw = os.environ.get(AUTO_INGEST_TTL_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_AUTO_INGEST_TTL
    try:
        ttl = float(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to default %.1fs",
            AUTO_INGEST_TTL_ENV,
            raw,
            DEFAULT_AUTO_INGEST_TTL,
        )
        return DEFAULT_AUTO_INGEST_TTL
    return max(0.0, ttl)


def _maybe_auto_ingest() -> bool:
    """Run incremental ingest if TTL is enabled and expired. Logs errors to stderr only."""
    global _last_ingest_ts

    ttl = _get_auto_ingest_ttl()
    if ttl <= 0:
        return False

    with _ingest_lock:
        now = time.monotonic()
        if _last_ingest_ts is not None and (now - _last_ingest_ts) < ttl:
            return False
        try:
            _run_ingest()
            _last_ingest_ts = time.monotonic()
            return True
        except Exception as exc:
            logger.warning(
                "Auto-ingest failed; continuing recall with existing index: %s",
                exc,
            )
            return False


def _configure_stderr_logging() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger("agent_mem")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    root.propagate = False


mcp = FastMCP("agent-mem")


def _run_recall(
    query: str,
    top_k: int = 5,
    source_agent: str | None = None,
    temporal_decay: bool = True,
    flag_superseded: bool = True,
    *,
    db_dir: str | Path | None = None,
    embed_query_fn: Callable[[str], list[float]] | None = None,
) -> list[dict[str, Any]]:
    hits = _recall(
        query=query,
        top_k=top_k,
        source_agent=source_agent,
        temporal_decay=temporal_decay,
        flag_superseded=flag_superseded,
        db_dir=resolve_store_dir(db_dir),
        embed_query_fn=embed_query_fn,
    )
    normalized: list[dict[str, Any]] = []
    for hit in hits:
        normalized.append(
            {
                "display_text": hit.get("display_text", hit["text"]),
                "source_agent": hit["source_agent"],
                "session_id": hit["session_id"],
                "turn_index": hit["turn_index"],
                "timestamp": hit["timestamp"],
                "file_paths": hit["file_paths"],
                "raw_score": hit["raw_score"],
                "final_score": hit["final_score"],
                "superseded": bool(hit.get("superseded", False)),
                "superseded_by": hit.get("superseded_by"),
                "role": hit["role"],
                "chunk_id": hit["chunk_id"],
            }
        )
    return normalized


def _run_ingest(
    *,
    db_dir: str | Path | None = None,
    claude_roots: list[Path] | None = None,
    antigravity_db: Path = DEFAULT_ANTIGRAVITY_DB,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, int]:
    target_dir = resolve_store_dir(db_dir)
    chunks, claude_count, ag_count = _load_local_chunks(
        claude_roots=claude_roots,
        antigravity_db=antigravity_db,
    )
    stats = upsert_chunks(chunks, db_dir=target_dir, embed_fn=embed_fn)
    logger.info(
        "ingest_now store=%s claude_sessions=%d antigravity_sessions=%d added=%d skipped=%d",
        target_dir,
        claude_count,
        ag_count,
        stats["added"],
        stats["skipped"],
    )
    return stats


@mcp.tool()
def recall(
    query: str,
    top_k: int = 5,
    source_agent: str | None = None,
    temporal_decay: bool = True,
    flag_superseded: bool = True,
) -> list[dict[str, Any]]:
    """Search cross-agent memory using hybrid vector + BM25 search with temporal decay."""
    _maybe_auto_ingest()
    return _run_recall(
        query=query,
        top_k=top_k,
        source_agent=source_agent,
        temporal_decay=temporal_decay,
        flag_superseded=flag_superseded,
    )


@mcp.tool()
def get_turns(
    session_id: str,
    start_turn: int,
    end_turn: int,
) -> list[dict[str, Any]]:
    """Fetch exact verbatim turns in [start_turn, end_turn] for provenance drill-down."""
    return _get_turns(
        session_id=session_id,
        start_turn=start_turn,
        end_turn=end_turn,
        db_dir=resolve_store_dir(),
    )


@mcp.tool()
def ingest_now() -> dict[str, int]:
    """Incrementally ingest local Claude Code and Antigravity logs into the LanceDB store."""
    global _last_ingest_ts

    with _ingest_lock:
        stats = _run_ingest()
        _last_ingest_ts = time.monotonic()
        return stats


def main() -> None:
    """Start the FastMCP stdio server."""
    _configure_stderr_logging()
    logger.info("Starting agent-mem FastMCP stdio server (store=%s)", resolve_store_dir())
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
