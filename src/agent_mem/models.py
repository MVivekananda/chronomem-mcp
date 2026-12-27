"""Core Pydantic schema, deterministic hashing, timestamp normalization, and path extraction."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SourceAgent = Literal["claude_code", "antigravity"]

# Strip URLs first so paths inside http(s)://... are not misclassified as local files.
_URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+", re.IGNORECASE)

# Windows absolute path: C:\dir\file.py or C:/dir/file.py
_WINDOWS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:[^\s\"'`<>|*?,;)\]]+)"
)

# Unix absolute path with at least one directory segment: /home/user/app.py
_UNIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.:/])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+"
)

# Known extensions for standalone filenames and extension-verified relative paths.
_KNOWN_EXT = (
    r"(?:py|pyi|js|mjs|cjs|ts|tsx|jsx|json|jsonl|yaml|yml|toml|ini|cfg|conf|"
    r"md|mdx|txt|csv|tsv|sql|db|sqlite|sqlite3|sh|bash|zsh|ps1|bat|cmd|"
    r"html|htm|css|scss|less|xml|svg|env|lock|rs|go|java|kt|c|h|cc|cpp|hpp|"
    r"rb|php|swift|scala|r|ipynb|dockerfile|gitignore|log|pbtxt|pb)"
)

# Relative path containing a slash/backslash:
# - ./foo or ../foo/bar
# - dir/file.ext or dir\subdir\file.ext
_RELATIVE_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_./\\])(?:\.\.?[\\/][A-Za-z0-9._\-\\/]+|[A-Za-z0-9._-]+(?:[\\/][A-Za-z0-9._-]+)+\.{_KNOWN_EXT})(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Standalone filename like pyproject.toml, redactor.py, MEMORY.md, .env
_BARE_FILE_RE = re.compile(
    rf"(?<![A-Za-z0-9_./\\-])(?:\.env(?:\.[A-Za-z0-9_-]+)?|[A-Za-z0-9_-]+\.{_KNOWN_EXT})(?!(?:[A-Za-z0-9_/\\-]|\.[A-Za-z0-9_]))",
    re.IGNORECASE,
)

# Truncate >6 fractional second digits (e.g. Go/SQLite nanoseconds) for Python's fromisoformat.
_FRAC_RE = re.compile(r"(\.\d{6})\d+")


def compute_chunk_id(
    source_agent: str,
    session_id: str,
    turn_index: int,
    text: str,
) -> str:
    """Return a deterministic SHA-256 hex digest for a memory chunk."""
    canonical = f"{source_agent}\x1f{session_id}\x1f{turn_index}\x1f{text}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_utc_timestamp(value: str | int | float | datetime | None) -> str:
    """Normalize a timestamp (ISO-8601 string, epoch number, or datetime) to ISO-8601 UTC (`Z`)."""
    if value is None:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    if isinstance(value, (int, float)):
        abs_val = abs(value)
        if abs_val >= 1e16:  # nanoseconds
            seconds = value / 1_000_000_000
        elif abs_val >= 1e13:  # microseconds
            seconds = value / 1_000_000
        elif abs_val >= 1e10:  # milliseconds
            seconds = value / 1_000
        else:  # seconds
            seconds = value
        dt = datetime.fromtimestamp(seconds, tz=timezone.utc)
        return dt.isoformat().replace("+00:00", "Z")

    raw = value.strip()
    if not raw:
        raise ValueError("Timestamp string cannot be empty.")

    # Handle SQLite/Go space separator and >6 fractional digits.
    normalized = _FRAC_RE.sub(r"\1", raw)
    if normalized.endswith("Z") or normalized.endswith("z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _clean_path(raw: str) -> str:
    return raw.rstrip(".,;:!?)]}\"'`")


def extract_file_paths(text: str) -> list[str]:
    """Extract unique file paths mentioned in text, preserving first-seen order."""
    if not text:
        return []

    sanitized = _URL_RE.sub(" ", text)

    # Collect (start, end, cleaned_path) spans so longer matches take precedence
    # (e.g. don't also emit `redactor.py` when `src/agent_mem/redactor.py` matched).
    matches: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for pattern in (_WINDOWS_PATH_RE, _UNIX_PATH_RE, _RELATIVE_PATH_RE, _BARE_FILE_RE):
        for m in pattern.finditer(sanitized):
            raw = m.group(0)
            cleaned = _clean_path(raw)
            if not cleaned or cleaned == "[REDACTED]" or cleaned.startswith("//"):
                continue
            start = m.start()
            end = start + len(cleaned)
            if _overlaps(start, end):
                continue
            # Ignore pure version/decimal tokens or trivial single-letter matches.
            if pattern is _BARE_FILE_RE and re.fullmatch(r"\d+\.\d+", cleaned):
                continue
            occupied.append((start, end))
            matches.append((start, end, cleaned))

    matches.sort(key=lambda item: item[0])

    seen: set[str] = set()
    result: list[str] = []
    for _, _, path in matches:
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


class MemoryChunk(BaseModel):
    """Normalized, secret-redacted turn extracted from an agent session transcript."""

    chunk_id: str = ""
    source_agent: SourceAgent
    session_id: str = Field(min_length=1)
    turn_index: int = Field(ge=0)
    timestamp: str
    role: str = Field(min_length=1)
    text: str
    file_paths: list[str] = Field(default_factory=list)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_timestamp(cls, value: str | int | float | datetime) -> str:
        return normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def _ensure_chunk_id(self) -> MemoryChunk:
        if not self.chunk_id:
            self.chunk_id = compute_chunk_id(
                self.source_agent,
                self.session_id,
                self.turn_index,
                self.text,
            )
        return self
