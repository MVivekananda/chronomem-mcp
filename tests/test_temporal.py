"""Tests for temporal decay scoring, supersession detection, and retriever integration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_mem.embedder import EMBEDDING_DIM
from agent_mem.models import MemoryChunk
from agent_mem.retriever import recall
from agent_mem.store import upsert_chunks
from agent_mem.temporal import apply_temporal_decay, flag_superseded, normalize_file_path


def _identical_vector_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]


def _identical_query_embed(_query: str) -> list[float]:
    return [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def test_normalize_file_path_cross_platform() -> None:
    assert normalize_file_path(r"src\auth.py") == "src/auth.py"
    assert normalize_file_path("./src/AUTH.py") == "src/auth.py"
    assert normalize_file_path(r"src\\agent_mem\store.py") == "src/agent_mem/store.py"


def test_temporal_decay_ranks_newer_above_older_and_preserves_raw_score() -> None:
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
    hits = [
        {
            "chunk_id": "old",
            "timestamp": "2026-10-28T12:00:00Z",  # 60 days old (2 half-lives)
            "score": 1.0,
        },
        {
            "chunk_id": "new",
            "timestamp": "2026-12-27T12:00:00Z",  # 0 days old
            "score": 1.0,
        },
        {
            "chunk_id": "future",
            "timestamp": "2026-12-30T12:00:00Z",  # clamped to age_days=0.0
            "score": 1.0,
        },
    ]

    decayed = apply_temporal_decay(hits, now=now, half_life_days=30.0)
    by_id = {h["chunk_id"]: h for h in decayed}

    assert by_id["new"]["raw_score"] == 1.0
    assert by_id["new"]["final_score"] == pytest.approx(1.0)
    assert by_id["future"]["final_score"] == pytest.approx(1.0)

    # 60 days / 30 half-life => decay = 0.25 => 0.3 + 0.7 * 0.25 = 0.475
    assert by_id["old"]["raw_score"] == 1.0
    assert by_id["old"]["final_score"] == pytest.approx(0.475)
    assert by_id["old"]["score"] == pytest.approx(0.475)
    assert decayed[-1]["chunk_id"] == "old"


def test_temporal_decay_rejects_non_positive_half_life() -> None:
    with pytest.raises(ValueError, match="positive"):
        apply_temporal_decay([], half_life_days=0.0)


def test_flag_superseded_cross_slash_and_keeps_raw_text() -> None:
    raw_old_text = "Use MD5 hashing for passwords."
    hits = [
        {
            "chunk_id": "c-old",
            "session_id": "sess-1",
            "turn_index": 0,
            "timestamp": "2026-11-01T10:00:00Z",
            "text": raw_old_text,
            "file_paths": [r"src\auth.py"],
        },
        {
            "chunk_id": "c-new",
            "session_id": "sess-2",
            "turn_index": 3,
            "timestamp": "2026-12-01T10:00:00Z",
            "text": "Switched to Argon2id hashing.",
            "file_paths": ["src/auth.py"],
        },
    ]

    result = flag_superseded(hits)
    old_item, new_item = result

    assert old_item["superseded"] is True
    assert old_item["superseded_by"] == {
        "session_id": "sess-2",
        "turn_index": 3,
        "timestamp": "2026-12-01T10:00:00Z",
        "shared_files": ["src/auth.py"],
    }
    assert old_item["text"] == raw_old_text
    assert old_item["display_text"].startswith(
        "[SUPERSEDED by sess-2 @ 2026-12-01T10:00:00Z on src/auth.py]"
    )
    assert raw_old_text in old_item["display_text"]

    assert new_item["superseded"] is False
    assert new_item["superseded_by"] is None
    assert new_item["display_text"] == "Switched to Argon2id hashing."


def test_flag_superseded_ignores_unrelated_files_and_equal_timestamps() -> None:
    hits = [
        {
            "chunk_id": "a",
            "session_id": "sess-1",
            "turn_index": 0,
            "timestamp": "2026-12-01T10:00:00Z",
            "text": "Touched auth.",
            "file_paths": ["src/auth.py"],
        },
        {
            "chunk_id": "b",
            "session_id": "sess-2",
            "turn_index": 0,
            "timestamp": "2026-12-01T10:00:00Z",  # identical timestamp
            "text": "Also touched auth at same instant.",
            "file_paths": ["src/auth.py"],
        },
        {
            "chunk_id": "c",
            "session_id": "sess-3",
            "turn_index": 0,
            "timestamp": "2026-12-10T10:00:00Z",  # newer, unrelated file
            "text": "Touched CSS.",
            "file_paths": ["web/theme.css"],
        },
    ]

    result = flag_superseded(hits)
    assert all(item["superseded"] is False for item in result)
    assert all(item["superseded_by"] is None for item in result)


def test_recall_temporal_vs_vanilla_and_table_wide_supersession(tmp_path: Path) -> None:
    db_dir = tmp_path / "temporal-db"
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)

    # Identical text/vectors ensure older vs newer comparison isolates temporal decay.
    # Older turn has an extra exact match keyword so vanilla BM25 ranks it first.
    older = MemoryChunk(
        source_agent="claude_code",
        session_id="sess-old",
        turn_index=0,
        timestamp="2026-09-01T12:00:00Z",
        role="assistant",
        text="JWT auth middleware decision decision",
        file_paths=[r"src\auth.py"],
    )
    newer = MemoryChunk(
        source_agent="antigravity",
        session_id="sess-new",
        turn_index=2,
        timestamp="2026-12-26T12:00:00Z",
        role="assistant",
        text="JWT auth middleware decision",
        file_paths=["src/auth.py"],
    )
    # Newer unrelated-text turn in table that shares src/auth.py (not returned for top_k=1)
    latest_ref = MemoryChunk(
        source_agent="antigravity",
        session_id="sess-latest",
        turn_index=5,
        timestamp="2026-12-27T11:00:00Z",
        role="assistant",
        text="Completely separate refactor note with zero query keywords",
        file_paths=["src/AUTH.py"],
    )

    upsert_chunks([older, newer, latest_ref], db_dir=db_dir, embed_fn=_identical_vector_embed)

    # Vanilla mode: no decay, no supersession flags, raw LanceDB ordering.
    vanilla = recall(
        "JWT auth middleware decision",
        top_k=3,
        temporal_decay=False,
        flag_superseded=False,
        db_dir=db_dir,
        embed_query_fn=_identical_query_embed,
    )
    assert len(vanilla) == 3
    assert vanilla[0]["raw_score"] == vanilla[0]["final_score"]
    assert "superseded" not in vanilla[0]
    assert "display_text" not in vanilla[0]
    # Exact vanilla ordering puts older (extra BM25 hit on "decision") ahead of or equal to newer.
    vanilla_ids = [h["session_id"] for h in vanilla]
    assert vanilla_ids.index("sess-old") < vanilla_ids.index("sess-new")

    # Temporal mode: newer outranks older, and both older turns are flagged superseded by sess-latest.
    temporal = recall(
        "JWT auth middleware decision",
        top_k=3,
        temporal_decay=True,
        half_life_days=30.0,
        flag_superseded=True,
        now=now,
        db_dir=db_dir,
        embed_query_fn=_identical_query_embed,
    )
    assert len(temporal) == 3
    by_sid = {h["session_id"]: h for h in temporal}
    temporal_sids = [h["session_id"] for h in temporal]
    assert temporal_sids.index("sess-new") < temporal_sids.index("sess-old")
    assert by_sid["sess-new"]["final_score"] > by_sid["sess-old"]["final_score"]
    assert by_sid["sess-new"]["superseded"] is True
    assert by_sid["sess-new"]["superseded_by"]["session_id"] == "sess-latest"
    assert by_sid["sess-new"]["display_text"].startswith("[SUPERSEDED by sess-latest")
    assert by_sid["sess-old"]["superseded"] is True
    assert by_sid["sess-old"]["raw_score"] > by_sid["sess-old"]["final_score"]
    assert by_sid["sess-latest"]["superseded"] is False


def test_table_wide_supersession_finds_newer_turn_outside_fetch_pool(tmp_path: Path) -> None:
    db_dir = tmp_path / "table-wide-db"
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)

    # Matching chunk for the query.
    old_auth = MemoryChunk(
        source_agent="claude_code",
        session_id="sess-old-auth",
        turn_index=0,
        timestamp="2026-12-01T12:00:00Z",
        role="assistant",
        text="Configured OAuth callback timeout settings",
        file_paths=[r"src\auth\oauth.py"],
    )
    # Four unrelated older chunks with higher vector match score than the distant newer ref
    fillers = [
        MemoryChunk(
            source_agent="claude_code",
            session_id=f"sess-filler-{i}",
            turn_index=0,
            timestamp="2026-11-01T12:00:00Z",
            role="assistant",
            text=f"Filler note {i} unrelated topic",
            file_paths=[f"docs/note_{i}.md"],
        )
        for i in range(4)
    ]
    # Newer turn touching the same file (POSIX path, mixed case) with orthogonal vector + zero BM25 overlap
    newer_ref = MemoryChunk(
        source_agent="antigravity",
        session_id="sess-newer-oauth",
        turn_index=1,
        timestamp="2026-12-27T11:00:00Z",
        role="assistant",
        text="Renamed environment variables for staging deployment",
        file_paths=["src/AUTH/oauth.py"],
    )

    all_chunks = [old_auth, *fillers, newer_ref]

    def custom_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            if "Renamed environment" in t:
                vecs.append([0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2))
            else:
                vecs.append([1.0, 0.0] + [0.0] * (EMBEDDING_DIM - 2))
        return vecs

    upsert_chunks(all_chunks, db_dir=db_dir, embed_fn=custom_embed)

    # With top_k=1, fetch_k=3 — newer_ref is outside the top 3 vector+BM25 pool.
    # Use similarity_threshold=0.0 to confirm file-path-only lookup finds it across the table.
    hits = recall(
        "Configured OAuth callback timeout settings",
        top_k=1,
        temporal_decay=True,
        flag_superseded=True,
        similarity_threshold=0.0,
        now=now,
        db_dir=db_dir,
        embed_query_fn=lambda _q: [1.0, 0.0] + [0.0] * (EMBEDDING_DIM - 2),
    )
    assert len(hits) == 1
    assert "vector" not in hits[0]
    assert hits[0]["session_id"] == "sess-old-auth"
    assert hits[0]["superseded"] is True
    assert hits[0]["superseded_by"]["session_id"] == "sess-newer-oauth"
    assert hits[0]["superseded_by"]["shared_files"] == ["src/auth/oauth.py"]


def test_semantic_gated_supersession_high_vs_low_cosine_similarity() -> None:
    hits = [
        {
            "chunk_id": "old-high",
            "session_id": "s1",
            "turn_index": 0,
            "timestamp": "2026-10-01T10:00:00Z",
            "text": "Use SQLite in src/store.py.",
            "file_paths": ["src/store.py"],
            "vector": [1.0, 0.0, 0.0],
        },
        {
            "chunk_id": "new-high",
            "session_id": "s2",
            "turn_index": 0,
            "timestamp": "2026-12-01T10:00:00Z",
            "text": "Switched src/store.py to LanceDB.",
            "file_paths": [r"src\store.py"],
            "vector": [0.9, 0.43588989, 0.0],  # cosine similarity == 0.9 >= 0.72
        },
        {
            "chunk_id": "old-low",
            "session_id": "s3",
            "turn_index": 0,
            "timestamp": "2026-10-01T10:00:00Z",
            "text": "Use strict mode in src/parser.py.",
            "file_paths": ["src/parser.py"],
            "vector": [1.0, 0.0, 0.0],
        },
        {
            "chunk_id": "new-low",
            "session_id": "s4",
            "turn_index": 0,
            "timestamp": "2026-12-01T10:00:00Z",
            "text": "Fixed docstring typo in src/parser.py.",
            "file_paths": ["src/parser.py"],
            "vector": [0.1, 0.99498744, 0.0],  # cosine similarity == 0.1 < 0.72
        },
    ]

    gated = flag_superseded(hits, similarity_threshold=0.72)
    by_id = {h["chunk_id"]: h for h in gated}

    assert by_id["old-high"]["superseded"] is True
    assert by_id["old-high"]["superseded_by"]["session_id"] == "s2"
    assert by_id["old-high"]["display_text"].startswith("[SUPERSEDED by s2")

    assert by_id["old-low"]["superseded"] is False
    assert by_id["old-low"]["superseded_by"] is None
    assert by_id["old-low"]["display_text"] == "Use strict mode in src/parser.py."

    # Threshold 0.0 reproduces file-path-only supersession.
    ungated = {h["chunk_id"]: h for h in flag_superseded(hits, similarity_threshold=0.0)}
    assert ungated["old-low"]["superseded"] is True


def test_recall_semantic_gate_and_strips_vector(tmp_path: Path) -> None:
    db_dir = tmp_path / "semantic-db"
    now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)

    old_chunk = MemoryChunk(
        source_agent="claude_code",
        session_id="s-arch",
        turn_index=0,
        timestamp="2026-12-01T12:00:00Z",
        role="assistant",
        text="Store embeddings in SQLite inside src/store.py",
        file_paths=["src/store.py"],
    )
    new_unrelated = MemoryChunk(
        source_agent="antigravity",
        session_id="s-typo",
        turn_index=0,
        timestamp="2026-12-26T12:00:00Z",
        role="assistant",
        text="Fixed docstring typo in src/store.py",
        file_paths=[r"src\store.py"],
    )

    def embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            if "docstring typo" in t:
                out.append([0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2))
            else:
                out.append([1.0, 0.0] + [0.0] * (EMBEDDING_DIM - 2))
        return out

    upsert_chunks([old_chunk, new_unrelated], db_dir=db_dir, embed_fn=embed)

    hits = recall(
        "SQLite embeddings src/store.py",
        top_k=2,
        similarity_threshold=0.72,
        now=now,
        db_dir=db_dir,
        embed_query_fn=lambda _q: [1.0, 0.0] + [0.0] * (EMBEDDING_DIM - 2),
    )
    by_sid = {h["session_id"]: h for h in hits}
    assert all("vector" not in h for h in hits)
    assert by_sid["s-arch"]["superseded"] is False
