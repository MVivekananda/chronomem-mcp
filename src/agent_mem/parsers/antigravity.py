"""Parser for Antigravity conversation transcripts.

Observed real local schema on Windows:
- Primary readable store: `%USERPROFILE%\\.gemini\\antigravity\\conversation_summaries.db` (SQLite).
  - `conversation_summaries`: `conversation_id`, `title`, `step_count`, `last_modified_time`,
    `last_user_input_time`, `workspace_uris`, `status`, `source`.
  - `conversations_fts`: FTS5 table where:
    - `chunk_index = -1` holds conversation metadata (`last_modified_time` and
      `last_step_created_at` in epoch nanoseconds, `title`, `workspace`, `project`).
    - `chunk_index >= 0` holds UTF-8 text in `user_body` and `agent_body` plus JSON-encoded
      byte-offset maps `user_step_byte_offsets` / `agent_step_byte_offsets` shaped like
      `[[step_idx, byte_offset], ...]`. Empty/tool-only steps are bare newline separators.
- Also provides `parse_antigravity_jsonl` for standalone JSONL transcript files.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

from agent_mem.models import MemoryChunk, extract_file_paths, normalize_utc_timestamp
from agent_mem.redactor import redact_text

DEFAULT_ANTIGRAVITY_DB = Path.home() / ".gemini" / "antigravity" / "conversation_summaries.db"

_TOOL_NOISE_TYPES = {
    "tool_use",
    "tool_result",
    "tool_call",
    "function_call",
    "function_response",
    "system",
    "metadata",
}


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def list_latest_antigravity_sessions(
    limit: int = 2,
    db_path: str | Path = DEFAULT_ANTIGRAVITY_DB,
) -> list[str]:
    """Return up to `limit` most recently modified Antigravity conversation IDs."""
    path = Path(db_path)
    if not path.is_file():
        return []

    con = _connect_readonly(path)
    try:
        rows = con.execute(
            """
            SELECT conversation_id
            FROM conversation_summaries
            ORDER BY last_modified_time DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [str(row[0]) for row in rows if row[0]]
    finally:
        con.close()


def _slice_body_by_offsets(
    body: str | None,
    raw_offsets: bytes | str | None,
    role: str,
    fallback_step: int,
) -> list[tuple[int, str, str]]:
    """Split an FTS body into `(step_idx, role, text)` tuples using JSON byte offsets."""
    if not body:
        return []

    body_bytes = body.encode("utf-8")
    parsed_offsets: list[tuple[int, int]] = []

    if raw_offsets:
        try:
            text_offsets = (
                raw_offsets.decode("utf-8")
                if isinstance(raw_offsets, (bytes, bytearray))
                else str(raw_offsets)
            )
            data = json.loads(text_offsets)
            if isinstance(data, list):
                for entry in data:
                    if (
                        isinstance(entry, list)
                        and len(entry) >= 2
                        and isinstance(entry[0], int)
                        and isinstance(entry[1], int)
                    ):
                        parsed_offsets.append((entry[0], entry[1]))
        except (ValueError, UnicodeDecodeError):
            parsed_offsets = []

    if not parsed_offsets:
        cleaned = body.strip()
        return [(fallback_step, role, cleaned)] if cleaned else []

    parsed_offsets.sort(key=lambda pair: pair[1])
    segments: list[tuple[int, str, str]] = []
    for i, (step_idx, start_byte) in enumerate(parsed_offsets):
        end_byte = parsed_offsets[i + 1][1] if i + 1 < len(parsed_offsets) else len(body_bytes)
        if start_byte < 0 or end_byte < start_byte or start_byte > len(body_bytes):
            continue
        piece = body_bytes[start_byte:min(end_byte, len(body_bytes))].decode("utf-8", errors="replace").strip()
        if piece:
            segments.append((step_idx, role, piece))
    return segments


def _normalize_role(raw_role: object) -> str:
    if not isinstance(raw_role, str):
        return "assistant"
    lowered = raw_role.strip().lower()
    if lowered in {"user", "human"}:
        return "user"
    if lowered in {"assistant", "model", "agent"}:
        return "assistant"
    return lowered or "assistant"


def parse_antigravity_db(
    db_path: str | Path = DEFAULT_ANTIGRAVITY_DB,
    *,
    conversation_ids: Iterable[str] | None = None,
    latest_n: int | None = None,
) -> list[MemoryChunk]:
    """Parse Antigravity conversations from `conversation_summaries.db` into `MemoryChunk` items."""
    path = Path(db_path)
    if not path.is_file():
        return []

    con = _connect_readonly(path)
    con.row_factory = sqlite3.Row
    try:
        if conversation_ids is not None:
            target_ids = list(conversation_ids)
        elif latest_n is not None:
            target_ids = [
                str(r["conversation_id"])
                for r in con.execute(
                    "SELECT conversation_id FROM conversation_summaries ORDER BY last_modified_time DESC LIMIT ?",
                    (latest_n,),
                ).fetchall()
            ]
        else:
            target_ids = [
                str(r["conversation_id"])
                for r in con.execute(
                    "SELECT conversation_id FROM conversation_summaries ORDER BY last_modified_time DESC"
                ).fetchall()
            ]

        if not target_ids:
            return []

        placeholders = ",".join("?" for _ in target_ids)
        summary_rows = {
            str(r["conversation_id"]): r
            for r in con.execute(
                f"""
                SELECT conversation_id, last_modified_time, last_user_input_time
                FROM conversation_summaries
                WHERE conversation_id IN ({placeholders})
                """,
                target_ids,
            ).fetchall()
        }

        fts_rows = con.execute(
            f"""
            SELECT conversation_id, chunk_index, chunk_first_step, last_modified_time,
                   last_step_created_at, user_step_byte_offsets, agent_step_byte_offsets,
                   user_body, agent_body
            FROM conversations_fts
            WHERE conversation_id IN ({placeholders})
            ORDER BY conversation_id, chunk_index ASC
            """,
            target_ids,
        ).fetchall()
    finally:
        con.close()

    meta_ts: dict[str, str] = {}
    turns_by_conv: dict[str, list[tuple[int, str, str]]] = {cid: [] for cid in target_ids}

    for row in fts_rows:
        cid = str(row["conversation_id"])
        chunk_idx = int(row["chunk_index"])
        if chunk_idx == -1:
            raw_ts = row["last_step_created_at"] or row["last_modified_time"]
            if raw_ts:
                try:
                    meta_ts[cid] = normalize_utc_timestamp(int(raw_ts))
                except (ValueError, TypeError, OverflowError):
                    pass
            continue

        first_step = int(row["chunk_first_step"] or 0)
        turns_by_conv.setdefault(cid, []).extend(
            _slice_body_by_offsets(row["user_body"], row["user_step_byte_offsets"], "user", first_step)
        )
        turns_by_conv.setdefault(cid, []).extend(
            _slice_body_by_offsets(row["agent_body"], row["agent_step_byte_offsets"], "assistant", first_step)
        )

    chunks: list[MemoryChunk] = []
    for cid in target_ids:
        summary = summary_rows.get(cid)
        timestamp = meta_ts.get(cid)
        if not timestamp and summary is not None:
            raw_summary_ts = summary["last_modified_time"] or summary["last_user_input_time"]
            try:
                timestamp = normalize_utc_timestamp(raw_summary_ts)
            except (ValueError, TypeError, OverflowError):
                timestamp = normalize_utc_timestamp(None)
        if not timestamp:
            timestamp = normalize_utc_timestamp(None)

        turns = sorted(turns_by_conv.get(cid, []), key=lambda item: item[0])
        for turn_index, (_step_idx, role, raw_text) in enumerate(turns):
            redacted = redact_text(raw_text)
            file_paths = extract_file_paths(redacted)
            chunks.append(
                MemoryChunk(
                    source_agent="antigravity",
                    session_id=cid,
                    turn_index=turn_index,
                    timestamp=timestamp,
                    role=role,
                    text=redacted,
                    file_paths=file_paths,
                )
            )

    return chunks


def _extract_jsonl_text(record: dict[str, object]) -> str:
    content = record.get("content")
    if content is None:
        content = record.get("text")
    if content is None and isinstance(record.get("message"), dict):
        content = record["message"].get("content")

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
            elif isinstance(block, dict) and block.get("type") in {None, "text"}:
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def parse_antigravity_jsonl(path: str | Path) -> list[MemoryChunk]:
    """Parse an Antigravity `.jsonl` transcript file into redacted `MemoryChunk` items."""
    file_path = Path(path)
    fallback_ts = normalize_utc_timestamp(file_path.stat().st_mtime)
    default_session_id = file_path.parent.name if file_path.name.startswith("transcript") else file_path.stem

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

            rec_type = str(record.get("type", "")).strip().lower()
            if rec_type in _TOOL_NOISE_TYPES:
                continue

            text = _extract_jsonl_text(record)
            if not text:
                continue

            raw_role = record.get("role") or record.get("sender")
            if raw_role is None and isinstance(record.get("message"), dict):
                raw_role = record["message"].get("role")
            if raw_role is None and rec_type:
                raw_role = rec_type
            role = _normalize_role(raw_role)

            raw_sid = record.get("session_id") or record.get("conversation_id") or record.get("sessionId")
            session_id = str(raw_sid).strip() if raw_sid else default_session_id

            raw_ts = record.get("timestamp") or record.get("created_at")
            try:
                timestamp = normalize_utc_timestamp(raw_ts) if raw_ts is not None else fallback_ts
            except (ValueError, TypeError, OverflowError):
                timestamp = fallback_ts

            redacted = redact_text(text)
            file_paths = extract_file_paths(redacted)

            chunks.append(
                MemoryChunk(
                    source_agent="antigravity",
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
