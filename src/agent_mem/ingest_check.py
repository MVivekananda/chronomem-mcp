"""CLI check that parses the latest 2 sessions from Claude Code and Antigravity.

Prints summary counts only — never outputs raw transcript text or raw secrets.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from agent_mem.models import MemoryChunk
from agent_mem.parsers.antigravity import (
    DEFAULT_ANTIGRAVITY_DB,
    list_latest_antigravity_sessions,
    parse_antigravity_db,
)
from agent_mem.parsers.claude_code import (
    list_latest_claude_sessions,
    parse_claude_code_jsonl,
)
from agent_mem.redactor import REDACTED


def _summarize_chunks(label: str, session_id: str, chunks: list[MemoryChunk]) -> str:
    roles = Counter(c.role for c in chunks)
    unique_paths = {p for c in chunks for p in c.file_paths}
    redacted_turns = sum(1 for c in chunks if REDACTED in c.text)
    role_summary = ", ".join(f"{k}={v}" for k, v in sorted(roles.items())) or "none"
    if chunks:
        ts_range = f"{chunks[0].timestamp} .. {chunks[-1].timestamp}"
    else:
        ts_range = "n/a"
    return (
        f"  - [{label}] session={session_id} | chunks={len(chunks)} | "
        f"roles=({role_summary}) | unique_paths={len(unique_paths)} | "
        f"redacted_chunks={redacted_turns} | ts={ts_range}"
    )


def run_check(
    *,
    limit: int = 2,
    claude_roots: list[Path] | None = None,
    antigravity_db: Path = DEFAULT_ANTIGRAVITY_DB,
) -> int:
    print(f"=== agent-mem-mcp ingest check (latest {limit} sessions per agent) ===")

    # Claude Code
    claude_files = list_latest_claude_sessions(limit=limit, roots=claude_roots)
    print(f"\nClaude Code: found {len(claude_files)} session file(s)")
    claude_total = 0
    for fpath in claude_files:
        chunks = parse_claude_code_jsonl(fpath)
        claude_total += len(chunks)
        sid = chunks[0].session_id if chunks else fpath.stem
        print(_summarize_chunks("claude_code", sid, chunks))
        print(f"    source={fpath}")

    # Antigravity
    ag_ids = list_latest_antigravity_sessions(limit=limit, db_path=antigravity_db)
    print(f"\nAntigravity: found {len(ag_ids)} session(s)")
    ag_total = 0
    if ag_ids:
        all_ag_chunks = parse_antigravity_db(antigravity_db, conversation_ids=ag_ids)
        by_id: dict[str, list[MemoryChunk]] = {cid: [] for cid in ag_ids}
        for chunk in all_ag_chunks:
            by_id.setdefault(chunk.session_id, []).append(chunk)
        for cid in ag_ids:
            chunks = by_id.get(cid, [])
            ag_total += len(chunks)
            print(_summarize_chunks("antigravity", cid, chunks))
        print(f"    source={antigravity_db}")

    print(
        f"\nTOTAL: claude_code={claude_total} chunks, "
        f"antigravity={ag_total} chunks, combined={claude_total + ag_total} chunks"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse latest Claude Code and Antigravity sessions and print summary counts."
    )
    parser.add_argument("--limit", type=int, default=2, help="Max sessions per tool (default: 2)")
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
    args = parser.parse_args(argv)
    return run_check(
        limit=args.limit,
        claude_roots=args.claude_root,
        antigravity_db=args.antigravity_db,
    )


if __name__ == "__main__":
    raise SystemExit(main())
