"""Tests for Claude Code JSONL parser."""

from __future__ import annotations

import json
import os
from pathlib import Path

from agent_mem.parsers.claude_code import list_latest_claude_sessions, parse_claude_code_jsonl
from agent_mem.redactor import REDACTED


def _write_jsonl(path: Path, records: list[object]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            if isinstance(rec, str):
                fh.write(rec + "\n")
            else:
                fh.write(json.dumps(rec) + "\n")


def test_parse_claude_code_jsonl_matches_real_schema(tmp_path: Path) -> None:
    session_file = tmp_path / "sess-primary.jsonl"
    secret = "sk-proj-RealLookingSecret99999"
    _write_jsonl(
        session_file,
        [
            {"type": "ai-title", "aiTitle": "Ignored metadata"},
            {"type": "attachment", "timestamp": "2026-11-09T03:38:27.000Z"},
            {
                "type": "user",
                "isSidechain": False,
                "sessionId": "sess-primary",
                "timestamp": "2026-11-09T03:38:28.323Z",
                "turnPosition": {"promptIndex": 1, "turnIndex": 1},
                "message": {
                    "role": "user",
                    "content": f"Review src/agent_mem/redactor.py and ignore key {secret}.",
                },
            },
            {
                "type": "assistant",
                "isSidechain": False,
                "sessionId": "sess-primary",
                "session_id": "sess-other-fork",
                "timestamp": "2026-11-09T03:38:39.385Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "Read", "input": {"path": "x.py"}}],
                },
            },
            {
                "type": "user",
                "isSidechain": False,
                "sessionId": "sess-primary",
                "timestamp": "2026-11-09T03:38:40.802Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "content": "raw file dump"}],
                },
            },
            {
                "type": "assistant",
                "isSidechain": True,
                "sessionId": "sess-primary",
                "timestamp": "2026-11-09T03:38:42.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Sidechain noise"}],
                },
            },
            "{not valid json",
            {
                "type": "assistant",
                "isSidechain": False,
                "sessionId": "sess-primary",
                "session_id": "sess-other-fork",
                "timestamp": "2026-11-09T03:39:00.000Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": r"Checked C:\repo\pyproject.toml."},
                        {"type": "tool_use", "name": "Grep", "input": {}},
                        {"type": "text", "text": "   "},
                    ],
                },
            },
        ],
    )

    chunks = parse_claude_code_jsonl(session_file)
    assert len(chunks) == 2

    first, second = chunks
    assert first.source_agent == "claude_code"
    assert first.session_id == "sess-primary"
    assert first.turn_index == 0
    assert first.role == "user"
    assert first.timestamp == "2026-11-09T03:38:28.323000Z"
    assert secret not in first.text
    assert REDACTED in first.text
    assert first.file_paths == ["src/agent_mem/redactor.py"]

    assert second.source_agent == "claude_code"
    assert second.session_id == "sess-primary"  # sessionId wins over session_id
    assert second.turn_index == 1
    assert second.role == "assistant"
    assert second.timestamp == "2026-11-09T03:39:00Z"
    assert second.text == r"Checked C:\repo\pyproject.toml."
    assert second.file_paths == [r"C:\repo\pyproject.toml"]

    # Re-parsing produces identical chunk_ids.
    again = parse_claude_code_jsonl(session_file)
    assert [c.chunk_id for c in again] == [c.chunk_id for c in chunks]


def test_list_latest_claude_sessions(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    files = [proj / "old.jsonl", proj / "mid.jsonl", proj / "new.jsonl"]
    for idx, fp in enumerate(files):
        fp.write_text("{}\n", encoding="utf-8")
        os.utime(fp, (1_700_000_000 + idx * 100, 1_700_000_000 + idx * 100))

    latest = list_latest_claude_sessions(limit=2, roots=[tmp_path])
    assert [p.name for p in latest] == ["new.jsonl", "mid.jsonl"]
