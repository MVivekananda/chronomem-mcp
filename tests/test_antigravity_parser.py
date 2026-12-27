"""Tests for Antigravity DB and JSONL parsers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from agent_mem.parsers.antigravity import (
    list_latest_antigravity_sessions,
    parse_antigravity_db,
    parse_antigravity_jsonl,
)
from agent_mem.redactor import REDACTED


def _build_mock_antigravity_db(db_path: Path) -> None:
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            last_modified_time TEXT NOT NULL,
            last_user_input_time TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE conversations_fts (
            conversation_id TEXT,
            chunk_index INTEGER,
            chunk_first_step INTEGER,
            chunk_last_step INTEGER,
            last_modified_time INTEGER,
            step_count INTEGER,
            last_step_created_at INTEGER,
            archived INTEGER,
            user_step_byte_offsets BLOB,
            agent_step_byte_offsets BLOB,
            title TEXT,
            workspace TEXT,
            project TEXT,
            user_body TEXT,
            agent_body TEXT
        )
        """
    )

    con.executemany(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?)",
        [
            ("conv-old", "Old", "2026-12-20 10:00:00.000000+00:00", "2026-12-20 09:59:00+00:00"),
            ("conv-mid", "Mid", "2026-12-25 10:00:00.000000+00:00", "2026-12-25 09:59:00+00:00"),
            ("conv-new", "New", "2026-12-27 17:05:18.0610471+00:00", "2026-12-27 17:02:38+00:00"),
        ],
    )

    # conv-new has UTF-8 em-dash, a secret, file paths, and tool-only newline placeholders.
    u0 = "Inspect src/agent_mem/models.py — token ghp_1234567890abcdefghij\n"
    u1 = "Now check tests/test_models.py.\n"
    user_body = u0 + u1
    user_offsets = json.dumps([[0, 0], [4, len(u0.encode("utf-8"))]]).encode("utf-8")

    a0 = "\n"  # tool-only step
    a1 = "Done reading models.py; updated ./pyproject.toml.\n"
    a2 = "\n"  # tool-only step
    a3 = "All checks look good.\n"
    agent_body = a0 + a1 + a2 + a3
    agent_offsets = json.dumps(
        [
            [1, 0],
            [2, len(a0.encode("utf-8"))],
            [3, len((a0 + a1).encode("utf-8"))],
            [5, len((a0 + a1 + a2).encode("utf-8"))],
        ]
    ).encode("utf-8")

    con.executemany(
        "INSERT INTO conversations_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "conv-new",
                -1,
                0,
                0,
                1_798_391_118_061_047_100,
                6,
                1_798_391_113_845_454_200,
                0,
                b"",
                b"",
                "New",
                "",
                "",
                "",
                "",
            ),
            (
                "conv-new",
                0,
                0,
                5,
                0,
                0,
                0,
                0,
                user_offsets,
                agent_offsets,
                "",
                "",
                "",
                user_body,
                agent_body,
            ),
            (
                "conv-mid",
                -1,
                0,
                0,
                1_798_192_800_000_000_000,
                1,
                1_798_192_800_000_000_000,
                0,
                b"",
                b"",
                "Mid",
                "",
                "",
                "",
                "",
            ),
            (
                "conv-mid",
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                b"[[0,0]]",
                b"",
                "",
                "",
                "",
                "Hello mid session",
                "",
            ),
        ],
    )
    con.commit()
    con.close()


def test_parse_antigravity_db_byte_offsets_and_latest_n(tmp_path: Path) -> None:
    db_path = tmp_path / "conversation_summaries.db"
    _build_mock_antigravity_db(db_path)

    latest = list_latest_antigravity_sessions(limit=2, db_path=db_path)
    assert latest == ["conv-new", "conv-mid"]

    chunks = parse_antigravity_db(db_path, latest_n=2)
    new_chunks = [c for c in chunks if c.session_id == "conv-new"]
    mid_chunks = [c for c in chunks if c.session_id == "conv-mid"]

    assert len(mid_chunks) == 1
    assert mid_chunks[0].role == "user"
    assert mid_chunks[0].text == "Hello mid session"

    assert len(new_chunks) == 4
    assert [(c.turn_index, c.role) for c in new_chunks] == [
        (0, "user"),
        (1, "assistant"),
        (2, "user"),
        (3, "assistant"),
    ]
    assert "ghp_1234567890abcdefghij" not in new_chunks[0].text
    assert REDACTED in new_chunks[0].text
    assert new_chunks[0].file_paths == ["src/agent_mem/models.py"]
    assert new_chunks[1].file_paths == ["models.py", "./pyproject.toml"]
    assert new_chunks[2].file_paths == ["tests/test_models.py"]
    assert all(c.timestamp.startswith("2026-12-27T17:05:13") for c in new_chunks)

    # Deterministic IDs across repeated reads.
    repeat = parse_antigravity_db(db_path, conversation_ids=["conv-new"])
    assert [c.chunk_id for c in repeat] == [c.chunk_id for c in new_chunks]


def test_parse_antigravity_jsonl_skips_noise_and_redacts(tmp_path: Path) -> None:
    path = tmp_path / "transcript.jsonl"
    lines = [
        {"type": "tool_call", "content": "rm -rf /tmp"},
        {"role": "user", "session_id": "ag-1", "timestamp": "2026-12-27T12:00:00Z", "text": "Use AIzaSyFakeKey1234567890 with app.py"},
        {"role": "model", "session_id": "ag-1", "timestamp": "2026-12-27T12:00:05Z", "content": [{"type": "text", "text": "   "}]},
        {"role": "model", "session_id": "ag-1", "timestamp": "2026-12-27T12:00:10Z", "content": [{"type": "text", "text": "Updated src/main.py"}]},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

    chunks = parse_antigravity_jsonl(path)
    assert len(chunks) == 2
    assert chunks[0].role == "user"
    assert "AIzaSyFakeKey1234567890" not in chunks[0].text
    assert REDACTED in chunks[0].text
    assert chunks[0].file_paths == ["app.py"]
    assert chunks[1].role == "assistant"
    assert chunks[1].file_paths == ["src/main.py"]
