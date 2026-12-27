"""Unit and integration tests for embedder, LanceDB store, and hybrid retriever."""

from __future__ import annotations

from pathlib import Path

import lancedb
import pyarrow as pa
import pytest

from agent_mem.embedder import EMBEDDING_DIM, EMBEDDING_MODEL
from agent_mem.models import MemoryChunk
from agent_mem.retriever import get_turns, recall
from agent_mem.store import (
    STORE_DIR_ENV,
    TABLE_NAME,
    open_or_create_table,
    resolve_store_dir,
    upsert_chunks,
)


def _sample_chunks() -> list[MemoryChunk]:
    return [
        MemoryChunk(
            source_agent="claude_code",
            session_id="sess-alpha",
            turn_index=0,
            timestamp="2026-12-01T10:00:00Z",
            role="user",
            text="Hit ERR_PG_POOL_EXHAUSTED in src/db/pool_manager.py during load testing.",
            file_paths=["src/db/pool_manager.py"],
        ),
        MemoryChunk(
            source_agent="claude_code",
            session_id="sess-alpha",
            turn_index=1,
            timestamp="2026-12-01T10:00:15Z",
            role="assistant",
            text="Raised max pool size and added backoff retries when acquiring connections.",
            file_paths=["src/db/pool_manager.py"],
        ),
        MemoryChunk(
            source_agent="claude_code",
            session_id="sess-alpha",
            turn_index=2,
            timestamp="2026-12-01T10:01:00Z",
            role="user",
            text="Unrelated note: updated CSS button spacing in web/styles/theme.css.",
            file_paths=["web/styles/theme.css"],
        ),
        MemoryChunk(
            source_agent="antigravity",
            session_id="sess-beta",
            turn_index=0,
            timestamp="2026-12-02T12:00:00Z",
            role="assistant",
            text="Authentication tokens failed validation because the container clock drifted ahead by 90 seconds.",
            file_paths=["src/auth/jwt_guard.py"],
        ),
    ]


def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
    return [[float(i + 1) / 100.0] + [0.0] * (EMBEDDING_DIM - 1) for i, _ in enumerate(texts)]


def test_resolve_store_dir_prefers_arg_then_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_dir = tmp_path / "env-db"
    arg_dir = tmp_path / "arg-db"
    monkeypatch.setenv(STORE_DIR_ENV, str(env_dir))

    assert resolve_store_dir() == env_dir
    assert resolve_store_dir(arg_dir) == arg_dir


def test_model_pin_mismatch_raises(tmp_path: Path) -> None:
    db = lancedb.connect(str(tmp_path / "mismatch"))
    bad_schema = pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("source_agent", pa.string()),
            pa.field("session_id", pa.string()),
            pa.field("turn_index", pa.int32()),
            pa.field("timestamp", pa.string()),
            pa.field("role", pa.string()),
            pa.field("text", pa.string()),
            pa.field("file_paths", pa.list_(pa.string())),
            pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
        ],
        metadata={b"embedding_model": b"some-other/embedding-model"},
    )
    db.create_table(TABLE_NAME, schema=bad_schema)

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        open_or_create_table(tmp_path / "mismatch")


def test_idempotent_upsert_skips_duplicates_without_reembedding(tmp_path: Path) -> None:
    db_dir = tmp_path / "idempotent-db"
    chunks = _sample_chunks()
    embed_calls: list[list[str]] = []

    def tracking_embed(texts: list[str]) -> list[list[float]]:
        embed_calls.append(list(texts))
        return _fake_embed_texts(texts)

    # Include an intra-batch duplicate to verify batch dedupe too.
    pass1 = upsert_chunks([*chunks, chunks[0]], db_dir=db_dir, embed_fn=tracking_embed)
    assert pass1 == {"added": 4, "skipped": 1}
    assert len(embed_calls) == 1
    assert len(embed_calls[0]) == 4

    # Second pass must skip 100% and never call the embedder.
    pass2 = upsert_chunks(chunks, db_dir=db_dir, embed_fn=tracking_embed)
    assert pass2 == {"added": 0, "skipped": 4}
    assert len(embed_calls) == 1

    # Adding 1 new chunk embeds only that 1 chunk.
    extra = MemoryChunk(
        source_agent="antigravity",
        session_id="sess-beta",
        turn_index=1,
        timestamp="2026-12-02T12:01:00Z",
        role="user",
        text="Confirmed NTP sync resolved the skew.",
        file_paths=[],
    )
    pass3 = upsert_chunks([*chunks, extra], db_dir=db_dir, embed_fn=tracking_embed)
    assert pass3 == {"added": 1, "skipped": 4}
    assert len(embed_calls) == 2
    assert len(embed_calls[1]) == 1

    table = open_or_create_table(db_dir)
    assert table.schema.metadata[b"embedding_model"].decode("utf-8") == EMBEDDING_MODEL
    assert table.count_rows() == 5


def test_hybrid_search_bm25_and_dense_vector_and_filtering(tmp_path: Path) -> None:
    db_dir = tmp_path / "hybrid-db"
    chunks = _sample_chunks()
    stats = upsert_chunks(chunks, db_dir=db_dir)
    assert stats == {"added": 4, "skipped": 0}

    expected_keys = {
        "chunk_id",
        "source_agent",
        "session_id",
        "turn_index",
        "timestamp",
        "role",
        "text",
        "file_paths",
        "score",
        "raw_score",
        "final_score",
        "superseded",
        "superseded_by",
        "display_text",
    }

    # Exact error code & file path (BM25 strength)
    exact_hits = recall("ERR_PG_POOL_EXHAUSTED src/db/pool_manager.py", top_k=3, db_dir=db_dir)
    assert exact_hits
    assert set(exact_hits[0].keys()) == expected_keys
    assert "ERR_PG_POOL_EXHAUSTED" in exact_hits[0]["text"]
    assert exact_hits[0]["file_paths"] == ["src/db/pool_manager.py"]

    # Paraphrased concept (dense vector strength) — shares minimal exact keywords
    semantic_hits = recall(
        "why were login credentials rejected due to time mismatch?",
        top_k=3,
        db_dir=db_dir,
    )
    assert semantic_hits
    assert semantic_hits[0]["session_id"] == "sess-beta"
    assert "clock drifted" in semantic_hits[0]["text"]

    # source_agent filter
    ag_only = recall("pool database tokens", top_k=10, source_agent="antigravity", db_dir=db_dir)
    assert ag_only
    assert all(h["source_agent"] == "antigravity" for h in ag_only)

    cc_only = recall("pool database tokens", top_k=10, source_agent="claude_code", db_dir=db_dir)
    assert cc_only
    assert all(h["source_agent"] == "claude_code" for h in cc_only)

    # Empty query or missing DB returns []
    assert recall("   ", db_dir=db_dir) == []
    assert recall("anything", db_dir=tmp_path / "does-not-exist") == []


def test_get_turns_range_and_ordering(tmp_path: Path) -> None:
    db_dir = tmp_path / "turns-db"
    chunks = _sample_chunks()
    # Insert out of order to confirm sorting by turn_index.
    upsert_chunks([chunks[2], chunks[0], chunks[3], chunks[1]], db_dir=db_dir, embed_fn=_fake_embed_texts)

    window = get_turns("sess-alpha", 0, 1, db_dir=db_dir)
    assert [t["turn_index"] for t in window] == [0, 1]
    assert [t["role"] for t in window] == ["user", "assistant"]
    assert all(t["session_id"] == "sess-alpha" for t in window)
    assert "vector" not in window[0]

    full = get_turns("sess-alpha", 0, 10, db_dir=db_dir)
    assert [t["turn_index"] for t in full] == [0, 1, 2]

    assert get_turns("sess-alpha", 2, 1, db_dir=db_dir) == []
    assert get_turns("missing-session", 0, 5, db_dir=db_dir) == []
