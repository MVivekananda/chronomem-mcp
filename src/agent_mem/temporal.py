"""Temporal decay scoring and cross-session file-path supersession detection."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from agent_mem.models import normalize_utc_timestamp

DEFAULT_HALF_LIFE_DAYS: float = 30.0
DEFAULT_SIMILARITY_THRESHOLD: float = 0.72
_SLASH_RUN_RE = re.compile(r"/+")


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Return cosine similarity between two numeric vectors, or 0.0 on empty/mismatched input."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _has_vector(value: Any) -> bool:
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return False


def normalize_file_path(path: str) -> str:
    """Normalize Windows/POSIX slashes, leading `./`, and case for path matching."""
    cleaned = path.strip().replace("\\", "/")
    cleaned = _SLASH_RUN_RE.sub("/", cleaned)
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lower()


def parse_utc_datetime(value: str | datetime | None) -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    iso = normalize_utc_timestamp(value)
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(timezone.utc)


def apply_temporal_decay(
    hits: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> list[dict[str, Any]]:
    """Blend each hit's score with exponential recency decay and re-sort descending.

    Formula:
        age_days = max(0.0, (now - chunk_ts).total_seconds() / 86400.0)
        decay = 0.5 ** (age_days / half_life_days)
        final_score = raw_score * (0.3 + 0.7 * decay)

    Preserves `raw_score` and writes `final_score` (also updating `score` to match).
    """
    if half_life_days <= 0:
        raise ValueError(f"half_life_days must be positive, got {half_life_days!r}.")

    now_utc = parse_utc_datetime(now) if now is not None else datetime.now(timezone.utc)

    scored: list[dict[str, Any]] = []
    for hit in hits:
        item = dict(hit)
        raw_score = float(item.get("raw_score", item.get("score", 0.0)))
        chunk_ts = parse_utc_datetime(item.get("timestamp"))
        age_days = max(0.0, (now_utc - chunk_ts).total_seconds() / 86400.0)
        decay = 0.5 ** (age_days / half_life_days)
        final_score = raw_score * (0.3 + 0.7 * decay)
        item["raw_score"] = raw_score
        item["final_score"] = final_score
        item["score"] = final_score
        scored.append(item)

    scored.sort(key=lambda row: row["final_score"], reverse=True)
    return scored


def flag_superseded(
    hits: list[dict[str, Any]],
    *,
    reference_turns: Iterable[dict[str, Any]] | None = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Flag older hits superseded by newer turns sharing a file path and semantic similarity.

    Requires overlapping normalized `file_paths` AND, when `similarity_threshold > 0`
    and both turns carry embedding vectors, `cosine_similarity >= similarity_threshold`.
    If vectors are absent on either turn, falls back cleanly to file-path-only matching.

    Sets on each returned hit (without mutating raw `text`):
      - `superseded`: bool
      - `superseded_by`: dict | None
      - `display_text`: banner-prefixed text when superseded, else raw `text`
    """
    candidates: list[dict[str, Any]] = [*hits]
    if reference_turns is not None:
        candidates.extend(reference_turns)

    # Precompute normalized metadata for every candidate once.
    prepared: list[tuple[dict[str, Any], datetime, str, int, set[str], Any]] = []
    for cand in candidates:
        ts = parse_utc_datetime(cand.get("timestamp"))
        sid = str(cand.get("session_id", ""))
        turn_idx = int(cand.get("turn_index", -1))
        norm_paths = {
            normalize_file_path(p)
            for p in (cand.get("file_paths") or [])
            if isinstance(p, str) and p.strip()
        }
        if norm_paths:
            prepared.append((cand, ts, sid, turn_idx, norm_paths, cand.get("vector")))

    flagged: list[dict[str, Any]] = []
    for hit in hits:
        item = dict(hit)
        raw_text = str(item.get("text", ""))
        hit_ts = parse_utc_datetime(item.get("timestamp"))
        hit_sid = str(item.get("session_id", ""))
        hit_turn = int(item.get("turn_index", -1))
        hit_id = item.get("chunk_id")
        hit_vec = item.get("vector")
        hit_paths = {
            normalize_file_path(p)
            for p in (item.get("file_paths") or [])
            if isinstance(p, str) and p.strip()
        }

        best_match: tuple[datetime, int, str, list[str]] | None = None
        if hit_paths:
            for cand, cand_ts, cand_sid, cand_turn, cand_paths, cand_vec in prepared:
                if hit_id is not None and cand.get("chunk_id") == hit_id:
                    continue
                if cand_sid == hit_sid and cand_turn == hit_turn:
                    continue
                if cand_ts <= hit_ts:
                    continue
                if cand_sid == hit_sid and cand_turn <= hit_turn:
                    continue

                shared = sorted(hit_paths & cand_paths)
                if not shared:
                    continue

                if similarity_threshold > 0.0 and _has_vector(hit_vec) and _has_vector(cand_vec):
                    if cosine_similarity(hit_vec, cand_vec) < similarity_threshold:
                        continue

                candidate_key = (cand_ts, cand_turn, cand_sid, shared)
                if best_match is None or (cand_ts, cand_turn, cand_sid) > (
                    best_match[0],
                    best_match[1],
                    best_match[2],
                ):
                    best_match = candidate_key

        if best_match is not None:
            sup_ts_dt, sup_turn, sup_sid, shared_files = best_match
            sup_ts_iso = normalize_utc_timestamp(sup_ts_dt)
            item["superseded"] = True
            item["superseded_by"] = {
                "session_id": sup_sid,
                "turn_index": sup_turn,
                "timestamp": sup_ts_iso,
                "shared_files": shared_files,
            }
            files_label = ", ".join(shared_files)
            item["display_text"] = (
                f"[SUPERSEDED by {sup_sid} @ {sup_ts_iso} on {files_label}]\n{raw_text}"
            )
        else:
            item["superseded"] = False
            item["superseded_by"] = None
            item["display_text"] = raw_text

        flagged.append(item)

    return flagged
