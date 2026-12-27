"""Tests for FastMCP stdio server tools using isolated tmp_path LanceDB fixtures."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from pathlib import Path

import pytest

from agent_mem import mcp_server
from agent_mem.embedder import EMBEDDING_DIM
from agent_mem.models import MemoryChunk
from agent_mem.store import DB_PATH_ENV, upsert_chunks


def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
    return [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]


def _fake_embed_query(_query: str) -> list[float]:
    return [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def _create_mock_claude_jsonl(root: Path) -> None:
    proj = root / "demo-project"
    proj.mkdir(parents=True)
    session = proj / "cc-sess-1.jsonl"
    records = [
        {
            "type": "user",
            "isSidechain": False,
            "sessionId": "cc-sess-1",
            "timestamp": "2026-12-01T10:00:00Z",
            "message": {"role": "user", "content": "Check src/auth.py token timeout settings."},
        },
        {
            "type": "assistant",
            "isSidechain": False,
            "sessionId": "cc-sess-1",
            "timestamp": "2026-12-01T10:01:00Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Set timeout to 30m in src/auth.py."}]},
        },
    ]
    session.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def _create_mock_antigravity_db(db_path: Path) -> None:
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
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?)",
        ("ag-sess-1", "Auth update", "2026-12-26 10:00:00+00:00", "2026-12-26 09:59:00+00:00"),
    )
    con.execute(
        "INSERT INTO conversations_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "ag-sess-1",
            -1,
            0,
            0,
            1_798_279_200_000_000_000,
            1,
            1_798_279_200_000_000_000,
            0,
            b"",
            b"",
            "Auth update",
            "",
            "",
            "",
            "",
        ),
    )
    con.execute(
        "INSERT INTO conversations_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "ag-sess-1",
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
            "Reduced timeout to 10m in src/auth.py.",
            "",
        ),
    )
    con.commit()
    con.close()


def test_fastmcp_registers_three_tools() -> None:
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {tool.name for tool in tools}
    assert names == {"recall", "get_turns", "ingest_now"}


def test_mcp_recall_and_get_turns_use_agent_mem_db_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "lancedb"
    monkeypatch.setenv(DB_PATH_ENV, str(db_dir))
    monkeypatch.setenv(mcp_server.AUTO_INGEST_TTL_ENV, "0")
    monkeypatch.setattr(mcp_server, "_recall", mcp_server._recall)

    chunks = [
        MemoryChunk(
            source_agent="claude_code",
            session_id="s-old",
            turn_index=0,
            timestamp="2026-10-01T10:00:00Z",
            role="assistant",
            text="Configured JWT expiry to 24h in src\\auth.py.",
            file_paths=[r"src\auth.py"],
        ),
        MemoryChunk(
            source_agent="claude_code",
            session_id="s-old",
            turn_index=1,
            timestamp="2026-10-01T10:01:00Z",
            role="user",
            text="Confirmed change looks fine.",
            file_paths=[],
        ),
        MemoryChunk(
            source_agent="antigravity",
            session_id="s-new",
            turn_index=0,
            timestamp="2026-12-26T10:00:00Z",
            role="assistant",
            text="Shortened JWT expiry to 1h in src/auth.py.",
            file_paths=["src/auth.py"],
        ),
    ]
    upsert_chunks(chunks, db_dir=db_dir, embed_fn=_fake_embed_texts)

    # Patch embed_query inside retriever so tests stay offline/fast and deterministic.
    import agent_mem.retriever as retriever_mod

    monkeypatch.setattr(retriever_mod, "embed_query", _fake_embed_query)

    hits = mcp_server.recall(query="JWT expiry auth", top_k=5)
    assert len(hits) == 3
    required_keys = {
        "display_text",
        "source_agent",
        "session_id",
        "turn_index",
        "timestamp",
        "file_paths",
        "raw_score",
        "final_score",
        "superseded",
    }
    assert required_keys.issubset(hits[0].keys())
    by_sid = {(h["session_id"], h["turn_index"]): h for h in hits}
    assert by_sid[("s-old", 0)]["superseded"] is True
    assert by_sid[("s-old", 0)]["display_text"].startswith("[SUPERSEDED by s-new")
    assert by_sid[("s-new", 0)]["superseded"] is False

    # Vanilla mode still returns consistent MCP keys.
    vanilla = mcp_server.recall(
        query="JWT expiry auth",
        top_k=2,
        source_agent="claude_code",
        temporal_decay=False,
        flag_superseded=False,
    )
    assert len(vanilla) == 2
    assert all(h["source_agent"] == "claude_code" for h in vanilla)
    assert all(required_keys.issubset(h.keys()) for h in vanilla)
    assert all(h["superseded"] is False for h in vanilla)

    # Exact provenance drill-down.
    turns = mcp_server.get_turns(session_id="s-old", start_turn=0, end_turn=1)
    assert [t["turn_index"] for t in turns] == [0, 1]
    assert turns[0]["text"] == "Configured JWT expiry to 24h in src\\auth.py."


def test_mcp_ingest_now_is_incremental_and_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "lancedb"
    claude_root = tmp_path / "claude_projects"
    ag_db = tmp_path / "conversation_summaries.db"
    _create_mock_claude_jsonl(claude_root)
    _create_mock_antigravity_db(ag_db)

    monkeypatch.setenv(DB_PATH_ENV, str(db_dir))
    real_load = mcp_server._load_local_chunks
    real_upsert = mcp_server.upsert_chunks
    monkeypatch.setattr(
        mcp_server,
        "_load_local_chunks",
        lambda **_kw: real_load(claude_roots=[claude_root], antigravity_db=ag_db),
    )
    monkeypatch.setattr(
        mcp_server,
        "upsert_chunks",
        lambda chunks, **kw: real_upsert(chunks, **{**kw, "embed_fn": _fake_embed_texts}),
    )

    first = mcp_server.ingest_now()
    assert first == {"added": 3, "skipped": 0}

    second = mcp_server.ingest_now()
    assert second == {"added": 0, "skipped": 3}


def test_logging_targets_stderr_only(capsys: pytest.CaptureFixture[str]) -> None:
    mcp_server._configure_stderr_logging()
    test_logger = logging.getLogger("agent_mem.mcp_server")
    test_logger.info("hello stderr")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "hello stderr" in captured.err


@pytest.fixture(autouse=True)
def _reset_auto_ingest_state() -> None:
    mcp_server._last_ingest_ts = None


def test_recall_auto_ingest_respects_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "lancedb"
    monkeypatch.setenv(DB_PATH_ENV, str(db_dir))
    monkeypatch.setenv(mcp_server.AUTO_INGEST_TTL_ENV, "60")

    calls: list[int] = []

    def fake_ingest() -> dict[str, int]:
        calls.append(1)
        return {"added": 0, "skipped": 0}

    monkeypatch.setattr(mcp_server, "_run_ingest", fake_ingest)
    monkeypatch.setattr(mcp_server, "_run_recall", lambda **_kw: [])

    # First call triggers auto-ingest.
    mcp_server.recall(query="hello")
    assert len(calls) == 1

    # Second call inside TTL window skips auto-ingest.
    mcp_server.recall(query="hello again")
    assert len(calls) == 1

    # Simulating TTL expiry triggers auto-ingest again.
    assert mcp_server._last_ingest_ts is not None
    mcp_server._last_ingest_ts -= 61.0
    mcp_server.recall(query="after ttl")
    assert len(calls) == 2


def test_recall_auto_ingest_disabled_when_ttl_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DB_PATH_ENV, str(tmp_path / "lancedb"))
    monkeypatch.setenv(mcp_server.AUTO_INGEST_TTL_ENV, "0")

    calls: list[int] = []
    monkeypatch.setattr(mcp_server, "_run_ingest", lambda: calls.append(1) or {"added": 0, "skipped": 0})
    monkeypatch.setattr(mcp_server, "_run_recall", lambda **_kw: [])

    mcp_server.recall(query="hello")
    mcp_server.recall(query="world")
    assert calls == []


def test_recall_auto_ingest_error_logs_to_stderr_and_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mcp_server._configure_stderr_logging()
    monkeypatch.setenv(DB_PATH_ENV, str(tmp_path / "lancedb"))
    monkeypatch.setenv(mcp_server.AUTO_INGEST_TTL_ENV, "60")

    def failing_ingest() -> dict[str, int]:
        raise RuntimeError("simulated locked transcript db")

    sentinel = [{"display_text": "ok", "source_agent": "claude_code", "session_id": "s1", "turn_index": 0, "timestamp": "2026-12-27T00:00:00Z", "file_paths": [], "raw_score": 1.0, "final_score": 1.0, "superseded": False}]
    monkeypatch.setattr(mcp_server, "_run_ingest", failing_ingest)
    monkeypatch.setattr(mcp_server, "_run_recall", lambda **_kw: sentinel)

    hits = mcp_server.recall(query="still works")
    assert hits == sentinel
    assert mcp_server._last_ingest_ts is None

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "simulated locked transcript db" in captured.err


def test_index_and_query_ingest_only_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import agent_mem.index_and_query as cli

    db_dir = tmp_path / "lancedb"
    claude_root = tmp_path / "claude_projects"
    ag_db = tmp_path / "conversation_summaries.db"
    _create_mock_claude_jsonl(claude_root)
    _create_mock_antigravity_db(ag_db)

    real_upsert = cli.upsert_chunks
    monkeypatch.setattr(
        cli,
        "upsert_chunks",
        lambda chunks, **kw: real_upsert(chunks, **{**kw, "embed_fn": _fake_embed_texts}),
    )

    rc = cli.main(
        [
            "--db-dir",
            str(db_dir),
            "--claude-root",
            str(claude_root),
            "--antigravity-db",
            str(ag_db),
            "--ingest-only",
            "--quiet",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
