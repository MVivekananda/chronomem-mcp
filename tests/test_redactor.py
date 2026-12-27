"""Tests for secret redaction."""

from __future__ import annotations

from agent_mem.redactor import REDACTED, redact_text


def test_redacts_api_keys() -> None:
    samples = [
        "sk-1234567890abcdefXYZ",
        "sk-proj-AbCdEf1234567890",
        "sk-ant-api03-ABCDEF1234567890",
        "AIzaSyD1234567890abcdefGHIJ",
        "ghp_1234567890abcdefghijKLMN",
        "gho_1234567890abcdefghijKLMN",
        "github_pat_1234567890abcdef_GHIJ",
        "AKIAIOSFODNN7EXAMPLE",
    ]
    for secret in samples:
        redacted = redact_text(f"leaked key: {secret} here")
        assert secret not in redacted, f"Secret not redacted: {secret}"
        assert REDACTED in redacted


def test_redacts_bearer_tokens() -> None:
    token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig=="
    redacted = redact_text(f"Authorization: Bearer {token}")
    assert token not in redacted
    assert f"Bearer {REDACTED}" in redacted


def test_redacts_env_secrets_and_preserves_non_secrets() -> None:
    env_block = "\n".join(
        [
            "OPENAI_API_KEY=sk-testsecret123456789",
            'export DB_PASSWORD="super secret pass"',
            "CLIENT_SECRET='my-client-secret'",
            "DATABASE_URL=postgres://user:pass@localhost:5432/app",
            "EMPTY_SECRET=",
            "PORT=8080",
            "NODE_ENV=production",
            "DEBUG=true",
        ]
    )
    redacted = redact_text(env_block)
    assert "sk-testsecret123456789" not in redacted
    assert "super secret pass" not in redacted
    assert "my-client-secret" not in redacted
    assert "postgres://user:pass@localhost:5432/app" not in redacted
    assert f"OPENAI_API_KEY={REDACTED}" in redacted
    assert f"export DB_PASSWORD={REDACTED}" in redacted
    assert f"CLIENT_SECRET={REDACTED}" in redacted
    assert f"DATABASE_URL={REDACTED}" in redacted
    assert "EMPTY_SECRET=" in redacted
    assert "PORT=8080" in redacted
    assert "NODE_ENV=production" in redacted
    assert "DEBUG=true" in redacted


def test_redaction_is_idempotent() -> None:
    raw = "key=sk-1234567890abcdef and OPENAI_API_KEY=mysecret123 and Bearer tok_1234567890"
    once = redact_text(raw)
    twice = redact_text(once)
    assert once == twice


def test_entropy_redacts_custom_secrets_near_context_keywords() -> None:
    custom_a = "k9Xm2Qp7Lw4Vz8Rb1Nc6Tf"
    custom_b = "Z3vA8nP1mK5rQ2wT9xY4bH"
    custom_c = "q7M4xL9pR2vN8kC1zF6wJd"

    assert REDACTED in redact_text(f"secret={custom_a}")
    assert custom_a not in redact_text(f"secret={custom_a}")

    assert REDACTED in redact_text(f"api_key: {custom_b}")
    assert custom_b not in redact_text(f"api_key: {custom_b}")

    assert REDACTED in redact_text(f"custom token: {custom_c}")
    assert custom_c not in redact_text(f"custom token: {custom_c}")


def test_entropy_preserves_git_sha_uuid_paths_and_urls() -> None:
    text = (
        "Commit e3b0c44298fc1c149afbf4c8996fb92427ae41e4 touched "
        "src/agent_mem/very_long_module_name.py for request "
        "550e8400-e29b-41d4-a716-446655440000 and linked "
        "https://example.com/api/v1/k9Xm2Qp7Lw4Vz8Rb1Nc6Tf."
    )
    assert redact_text(text) == text

    # Even adjacent to a secret keyword, git SHAs and UUIDs must not be masked.
    ctx_safe = (
        "token commit e3b0c44298fc1c149afbf4c8996fb92427ae41e4 "
        "auth id 550e8400-e29b-41d4-a716-446655440000 "
        "api_key: src/agent_mem/very_long_module_name.py"
    )
    assert redact_text(ctx_safe) == ctx_safe
