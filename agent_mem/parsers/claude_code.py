"""Parser for Claude Code `.jsonl` session transcripts.

Observed real local schema (e.g. under `~/.claude-omniroute/projects/` or `~/.claude/projects/`):
- Top-level `type`: `"user"`, `"assistant"`, or metadata (`"attachment"`, `"system"`, `"ai-title"`, etc.).
- `sessionId`: UUID string matching the `.jsonl` filename (primary over `session_id`).
- `timestamp`: ISO-8601 UTC string (e.g. `"2026-11-09T03:38:28.323Z"`).
- `isSidechain`: bool (sidechain/subagent records skipped by default).
- `message.role`: `"user"` or `"assistant"`.
- `message.content`: `str` or `list` of blocks (`type` in `{"text", "tool_use", "tool_result"}`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from agent_mem.models import MemoryChunk, extract_file_paths, normalize_utc_timestamp
from agent_mem.redactor import redact_text

_KEEP_TYPES = {"user", "assistant"}


def default_claude_project_roots() -> list[Path]:
    """Return existing Claude Code project directories to search for `.jsonl` transcripts."""
    candidates: list[Path] = []
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    if config_dir:
        candidates.append(Path(config_dir) / "projects")

    home = Path.home()
    candidates.extend(
        [
            home / ".claude" / "projects",
            home / ".claude-omniroute" / "projects",
        ]
    )

    seen: set[Path] = set()
    existing: list[Path] = []
    for path in candidates:
        resolved = path.resolve() if path.exists() else path
        if path.is_dir() and resolved not in seen:
            seen.add(resolved)
            existing.append(path)
    return existing


def list_latest_claude_sessions(
    limit: int = 2,
    roots: Iterable[Path] | None = None,
) -> list[Path]:
    """Return up to `limit` most recently modified Claude Code `.jsonl` session files."""
    search_roots = list(roots) if roots is not None else default_claude_project_roots()
    files: list[Path] = []
    for root in search_roots:
        if root.is_dir():
            files.extend(p for p in root.rglob("*.jsonl") if p.is_file())
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def _extract_claude_text(content: object) -> str:
    """Extract only human/assistant text from `message.content`, dropping tool blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def parse_claude_code_jsonl(
    path: str | Path,
    *,
    include_sidechains: bool = False,
) -> list[MemoryChunk]:
    """Parse a Claude Code `.jsonl` session file into redacted `MemoryChunk` items."""
    file_path = Path(path)
    fallback_ts = normalize_utc_timestamp(file_path.stat().st_mtime)
    default_session_id = file_path.stem

    chunks: list[MemoryChunk] = []
    turn_index = 0

    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw_line = line.strip()
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                continue

            if not isinstance(record, dict):
                continue

            record_type = record.get("type")
            if record_type not in _KEEP_TYPES:
                continue

            if not include_sidechains and record.get("isSidechain") is True:
                continue

            message = record.get("message")
            if not isinstance(message, dict):
                continue

            text = _extract_claude_text(message.get("content"))
            if not text:
                # Skip empty or tool_use/tool_result-only records.
                continue

            role_raw = message.get("role")
            role = role_raw.strip() if isinstance(role_raw, str) and role_raw.strip() else str(record_type)

            sid_raw = record.get("sessionId") or record.get("session_id")
            session_id = sid_raw.strip() if isinstance(sid_raw, str) and sid_raw.strip() else default_session_id

            ts_raw = record.get("timestamp")
            try:
                timestamp = normalize_utc_timestamp(ts_raw) if ts_raw is not None else fallback_ts
            except (ValueError, TypeError, OverflowError):
                timestamp = fallback_ts

            redacted = redact_text(text)
            file_paths = extract_file_paths(redacted)

            chunks.append(
                MemoryChunk(
                    source_agent="claude_code",
                    session_id=session_id,
                    turn_index=turn_index,
                    timestamp=timestamp,
                    role=role,
                    text=redacted,
                    file_paths=file_paths,
                )
            )
            turn_index += 1

    return chunks
