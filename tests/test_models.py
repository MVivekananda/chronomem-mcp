"""Tests for MemoryChunk model, deterministic SHA-256 IDs, timestamps, and path extraction."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent_mem.models import (
    MemoryChunk,
    compute_chunk_id,
    extract_file_paths,
    normalize_utc_timestamp,
)


def test_deterministic_chunk_id_deduplication() -> None:
    kwargs = dict(
        source_agent="claude_code",
        session_id="sess-1",
        turn_index=0,
        text="Updated src/agent_mem/redactor.py",
    )
    c1 = MemoryChunk(timestamp="2026-11-09T03:38:28.323Z", role="user", **kwargs)
    c2 = MemoryChunk(timestamp="2026-11-09T03:38:28.323Z", role="user", **kwargs)

    assert c1.chunk_id == c2.chunk_id
    assert len(c1.chunk_id) == 64
    assert c1.chunk_id == compute_chunk_id(**kwargs)

    # Deduplicating by chunk_id collapses identical turns.
    assert len({c1.chunk_id: c1, c2.chunk_id: c2}) == 1


def test_chunk_id_changes_when_any_identity_field_differs() -> None:
    base = compute_chunk_id("claude_code", "s1", 0, "hello")
    assert base != compute_chunk_id("antigravity", "s1", 0, "hello")
    assert base != compute_chunk_id("claude_code", "s2", 0, "hello")
    assert base != compute_chunk_id("claude_code", "s1", 1, "hello")
    assert base != compute_chunk_id("claude_code", "s1", 0, "hello!")


def test_invalid_source_agent_and_negative_turn_rejected() -> None:
    with pytest.raises(ValidationError):
        MemoryChunk(
            source_agent="other",  # type: ignore[arg-type]
            session_id="s1",
            turn_index=0,
            timestamp="2026-11-09T03:38:28Z",
            role="user",
            text="hi",
        )

    with pytest.raises(ValidationError):
        MemoryChunk(
            source_agent="claude_code",
            session_id="s1",
            turn_index=-1,
            timestamp="2026-11-09T03:38:28Z",
            role="user",
            text="hi",
        )


def test_normalize_utc_timestamp_variants() -> None:
    assert normalize_utc_timestamp("2026-11-09T03:38:28.323Z") == "2026-11-09T03:38:28.323000Z"
    assert (
        normalize_utc_timestamp("2026-12-27 17:05:18.0610471+00:00")
        == "2026-12-27T17:05:18.061047Z"
    )
    assert normalize_utc_timestamp("2026-12-27T22:30:00+05:30") == "2026-12-27T17:00:00Z"
    # Epoch nanoseconds (from Antigravity conversations_fts)
    assert normalize_utc_timestamp(1_798_391_118_061_047_100).startswith("2026-12-27T17:05:18")


def test_extract_file_paths_mixed_platforms_and_dedupe() -> None:
    text = (
        r"Check C:\Users\dev\proj\main.py, /etc/nginx/nginx.conf, and "
        r"src/agent_mem/redactor.py (also ./config.yaml and pyproject.toml). "
        r"Ignore https://example.com/api/v1/schema.json and plain ratio and/or. "
        r"Duplicate mention: src/agent_mem/redactor.py and .env."
    )
    paths = extract_file_paths(text)
    assert paths == [
        r"C:\Users\dev\proj\main.py",
        "/etc/nginx/nginx.conf",
        "src/agent_mem/redactor.py",
        "./config.yaml",
        "pyproject.toml",
        ".env",
    ]
