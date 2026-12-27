"""CLI script to index local transcripts into LanceDB, verify idempotency, and run hybrid recall."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent_mem.models import MemoryChunk
from agent_mem.parsers.antigravity import (
    DEFAULT_ANTIGRAVITY_DB,
    list_latest_antigravity_sessions,
    parse_antigravity_db,
)
from agent_mem.parsers.claude_code import (
    default_claude_project_roots,
    list_latest_claude_sessions,
    parse_claude_code_jsonl,
)
from agent_mem.retriever import recall
from agent_mem.store import resolve_store_dir, upsert_chunks


def _load_local_chunks(
    *,
    limit: int | None = None,
    claude_roots: list[Path] | None = None,
    antigravity_db: Path = DEFAULT_ANTIGRAVITY_DB,
) -> tuple[list[MemoryChunk], int, int]:
    chunks: list[MemoryChunk] = []

    if limit is not None:
        claude_files = list_latest_claude_sessions(limit=limit, roots=claude_roots)
        ag_ids = list_latest_antigravity_sessions(limit=limit, db_path=antigravity_db)
    else:
        roots = claude_roots if claude_roots is not None else default_claude_project_roots()
        claude_files = []
        for root in roots:
            if root.is_dir():
                claude_files.extend(p for p in root.rglob("*.jsonl") if p.is_file())
        claude_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        ag_ids = list_latest_antigravity_sessions(limit=10_000, db_path=antigravity_db)

    for fpath in claude_files:
        chunks.extend(parse_claude_code_jsonl(fpath))

    if ag_ids:
        chunks.extend(parse_antigravity_db(antigravity_db, conversation_ids=ag_ids))

    return chunks, len(claude_files), len(ag_ids)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Index local Claude Code and Antigravity logs into LanceDB and optionally query."
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="LanceDB directory (default: AGENT_MEM_DB_PATH, AGENT_MEM_LANCEDB_DIR, or ~/.agent-mem/lancedb).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max sessions per agent (default: all local sessions).",
    )
    parser.add_argument(
        "--claude-root",
        type=Path,
        action="append",
        default=None,
        help="Optional Claude Code projects root (repeatable).",
    )
    parser.add_argument(
        "--antigravity-db",
        type=Path,
        default=DEFAULT_ANTIGRAVITY_DB,
        help="Path to Antigravity conversation_summaries.db.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a hybrid search query and print top results with provenance.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of hybrid search results to print (default: 5).",
    )
    parser.add_argument(
        "--source-agent",
        choices=["claude_code", "antigravity"],
        default=None,
        help="Optional source_agent filter for --query.",
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Run a single incremental ingestion pass only (skip Pass 2 check and --query).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout output (suitable for hooks; exits 0 on success).",
    )
    args = parser.parse_args(argv)

    def _emit(msg: str = "") -> None:
        if not args.quiet:
            print(msg)

    db_dir = resolve_store_dir(args.db_dir)
    chunks, claude_count, ag_count = _load_local_chunks(
        limit=args.limit,
        claude_roots=args.claude_root,
        antigravity_db=args.antigravity_db,
    )
    _emit("=== agent-mem-mcp index_and_query ===")
    _emit(f"Store: {db_dir}")
    _emit(
        f"Loaded {len(chunks)} chunk(s) "
        f"(claude_code sessions={claude_count}, antigravity sessions={ag_count})"
    )

    first = upsert_chunks(chunks, db_dir=db_dir)
    _emit(f"Pass 1: added={first['added']}, skipped={first['skipped']}")

    if args.ingest_only:
        return 0

    second = upsert_chunks(chunks, db_dir=db_dir)
    _emit(f"Pass 2: added={second['added']}, skipped={second['skipped']}")
    if second["added"] != 0:
        if args.quiet:
            print("ERROR: Idempotency check failed (Pass 2 added > 0).", file=sys.stderr)
        else:
            print("ERROR: Idempotency check failed (Pass 2 added > 0).")
        return 1

    if args.query:
        _emit(f"\n=== Top {args.top_k} hybrid results for: {args.query!r} ===")
        hits = recall(
            args.query,
            top_k=args.top_k,
            source_agent=args.source_agent,
            db_dir=db_dir,
        )
        if not hits:
            _emit("No matches found.")
        for rank, hit in enumerate(hits, start=1):
            snippet = " ".join(hit["text"].split())
            if len(snippet) > 180:
                snippet = snippet[:177] + "..."
            paths_str = ", ".join(hit["file_paths"][:5]) if hit["file_paths"] else "none"
            _emit(
                f"{rank}. score={hit['score']:.4f} | {hit['source_agent']} | "
                f"session={hit['session_id']} | turn={hit['turn_index']} | "
                f"role={hit['role']} | ts={hit['timestamp']}"
            )
            _emit(f"   paths: {paths_str}")
            _emit(f"   text:  {snippet}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
