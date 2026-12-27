"""Secret redaction for session transcript chunks before storage or display."""

from __future__ import annotations

import math
import re
from collections import Counter

REDACTED = "[REDACTED]"
ENTROPY_MIN_LENGTH: int = 20
ENTROPY_THRESHOLD: float = 4.2

# Order matters:
# 1. Whole .env secret assignments first (prevents leaving quoted suffixes behind).
# 2. Bearer tokens.
# 3. Standalone API keys / access key IDs.

# Matches .env-style assignments like:
#   OPENAI_API_KEY=sk-...
#   export DB_PASSWORD="my secret password"
#   CLIENT_SECRET='abc123'
# Does NOT match non-secret env vars like PORT=8080 or NODE_ENV=production.
_ENV_SECRET_KEY = (
    r"(?:[A-Z0-9_]*(?:API_?KEY|SECRET(?:_?KEY)?|ACCESS_?KEY|PRIVATE_?KEY|"
    r"AUTH_?KEY|TOKEN|PASSWORD|PASSWD|CREDENTIAL(?:S)?|DATABASE_URL|"
    r"MONGO(?:DB)?_URI|REDIS_URL|CONN(?:ECTION)?_STRING|DSN)|PWD)"
)
_ENV_SECRET_RE = re.compile(
    rf"(?im)(?P<prefix>(?:^|[ \t;,])(?:export[ \t]+)?(?P<key>{_ENV_SECRET_KEY})[ \t]*=[ \t]*)"
    r"(?P<val>\"[^\"\r\n]+\"|'[^'\r\n]+'|[^\s\"'#;,\r\n]+)"
)

# Bearer tokens (JWTs, opaque API tokens, base64 tokens).
_BEARER_RE = re.compile(
    r"(?i)\bBearer\s+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{8,}"
)

# Standalone API key patterns.
_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic / OpenRouter / Stripe-style sk- keys
    re.compile(r"\bsk-(?:(?:proj|ant|live|test|or)-[A-Za-z0-9_-]{6,}|[A-Za-z0-9_-]{12,})\b"),
    # Google / Gemini API keys
    re.compile(r"\bAIza[0-9A-Za-z_-]{12,}\b"),
    # GitHub classic & fine-grained PATs
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    # AWS Access Key IDs (AKIA + 16 uppercase alphanumeric chars)
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


# Entropy-based detection for custom high-entropy tokens near secret-context keywords.
_SECRET_CONTEXT_KW = (
    r"(?:api[_-]?key|private[_-]?key|secret|token|password|passwd|auth|credential(?:s)?)"
)
_ENTROPY_CONTEXT_RE = re.compile(
    rf"(?i)(?P<prefix>\b{_SECRET_CONTEXT_KW}\b[^\r\n]{{0,10}}?[:=\s\"']{{1,4}})"
    r"(?P<val>[A-Za-z0-9+/=_-]{20,})"
)
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_HEX_RE = re.compile(r"^[0-9a-f]+$", re.IGNORECASE)
_FILE_EXT_AFTER_RE = re.compile(
    r"^\.(?:py|pyi|js|mjs|ts|tsx|jsx|json|jsonl|yaml|yml|toml|md|txt|sql|db|sh|ps1|go|rs|java|c|cpp|h|env|log)\b",
    re.IGNORECASE,
)


def _shannon_entropy(token: str) -> float:
    """Return Shannon entropy in bits per character."""
    if not token:
        return 0.0
    counts = Counter(token)
    length = len(token)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _replace_env_secret(match: re.Match[str]) -> str:
    val = match.group("val")
    stripped = val.strip("\"'")
    if stripped == REDACTED:
        return match.group(0)
    return f"{match.group('prefix')}{REDACTED}"


def _replace_entropy_secret(match: re.Match[str]) -> str:
    val = match.group("val")
    if len(val) < ENTROPY_MIN_LENGTH:
        return match.group(0)
    if _UUID_RE.match(val) or _HEX_RE.match(val):
        return match.group(0)
    # Skip URL path segments and filenames immediately followed by a source extension.
    text = match.string
    val_start, val_end = match.span("val")
    if val_start >= 3 and text[max(0, val_start - 10) : val_start].lower().endswith(("http://", "https://")):
        return match.group(0)
    if _FILE_EXT_AFTER_RE.match(text[val_end : val_end + 12]):
        return match.group(0)
    if _shannon_entropy(val) >= ENTROPY_THRESHOLD:
        return f"{match.group('prefix')}{REDACTED}"
    return match.group(0)


def redact_text(text: str) -> str:
    """Mask API keys, bearer tokens, .env secrets, and contextual high-entropy tokens."""
    if not text:
        return text

    result = _ENV_SECRET_RE.sub(_replace_env_secret, text)
    result = _BEARER_RE.sub(f"Bearer {REDACTED}", result)
    for pattern in _API_KEY_PATTERNS:
        result = pattern.sub(REDACTED, result)
    result = _ENTROPY_CONTEXT_RE.sub(_replace_entropy_secret, result)
    return result
