# chronomem-mcp

## Project Purpose
Local-first FastMCP stdio server (package/CLI entrypoint `agent-mem-mcp`, module `agent_mem`) indexing Claude Code and Antigravity session transcripts into LanceDB with hybrid search, temporal decay, and semantic-gated supersession flagging (threshold `0.72`).
Uses zero cloud LLMs: deterministic SHA-256 chunk IDs, regex + Shannon entropy secret redaction before write, pinned local embeddings (`fastembed`), and exact provenance drill-down.

## Commands
```powershell
# Install/sync dependencies (Python >=3.11)
uv sync

# Run full test suite / single test file
uv run pytest
uv run pytest tests/test_mcp_server.py

# Inspect latest local sessions (summary counts only, no raw text/secrets)
uv run ingest-check

# Index local sessions into ~/.agent-mem/lancedb, prove Pass 2 added==0, and query
uv run index-and-query --query "database migration decision"

# Single silent incremental ingest pass (suitable for Claude Code Stop hooks)
uv run index-and-query --ingest-only --quiet

# Run 25-scenario benchmark (15 positive + 10 adversarial negatives, uses TemporaryDirectory)
uv run python eval_temporal.py

# Start FastMCP stdio server (logs to stderr only)
uv run agent-mem-mcp
```

## Architecture & Data Flow
Modules under `agent_mem/` (plus root `eval_temporal.py`):
- `models.py` — `MemoryChunk` (Pydantic), `compute_chunk_id`, `normalize_utc_timestamp`, `extract_file_paths`.
- `redactor.py` — `REDACTED` (`"[REDACTED]"`), `ENTROPY_MIN_LENGTH` (`20`), `ENTROPY_THRESHOLD` (`4.2`), `redact_text` (regex + contextual Shannon entropy).
- `parsers/claude_code.py` — `default_claude_project_roots`, `list_latest_claude_sessions`, `parse_claude_code_jsonl`.
- `parsers/antigravity.py` — `DEFAULT_ANTIGRAVITY_DB`, `list_latest_antigravity_sessions`, `parse_antigravity_db`, `parse_antigravity_jsonl`.
- `embedder.py` — pinned `EMBEDDING_MODEL` (`BAAI/bge-small-en-v1.5`, 384 dims), lazy `embed_texts`, `embed_query`.
- `store.py` — `DEFAULT_STORE_DIR` (`~/.agent-mem/lancedb`), `DB_PATH_ENV` (`AGENT_MEM_DB_PATH`), `STORE_DIR_ENV` (`AGENT_MEM_LANCEDB_DIR`), `TABLE_NAME` (`memory_chunks`), `upsert_chunks`, `ensure_fts_index`.
- `temporal.py` — `DEFAULT_HALF_LIFE_DAYS` (`30.0`), `DEFAULT_SIMILARITY_THRESHOLD` (`0.72`), `cosine_similarity`, `normalize_file_path`, `parse_utc_datetime`, `apply_temporal_decay`, `flag_superseded`.
- `retriever.py` — `recall` (hybrid vector + BM25 FTS with `RRFReranker`, optional decay, semantic-gated supersession, strips `vector` before return), `get_turns`.
- `mcp_server.py` — `FastMCP("agent-mem")` stdio server exposing `recall` (TTL-gated auto-ingest via `AGENT_MEM_AUTO_INGEST_TTL`, default `60s`, `0` disables), `get_turns`, and `ingest_now`.
- `ingest_check.py` / `index_and_query.py` — summary-only ingest check and indexing/query CLIs (`--ingest-only`, `--quiet`).
- `eval_temporal.py` (repo root) — Vanilla-vs-Temporal + supersession benchmark.

Data flow:
```text
Write: transcript -> parse -> redact_text -> extract_file_paths -> MemoryChunk (SHA-256 chunk_id) -> skip existing IDs -> embed_texts -> LanceDB memory_chunks + FTS index
Read:  query -> embed_query + BM25 FTS (top_k*3) -> RRFReranker -> apply_temporal_decay -> flag_superseded (table-wide newer refs) -> top_k | get_turns(session_id, start, end)
```

`recall()` contract:
- Returns `chunk_id`, `source_agent`, `session_id`, `turn_index`, `timestamp`, `role`, `text`, `file_paths`, `raw_score`, `final_score`, and `score` (`== final_score`).
- Temporal decay: `final_score = raw_score * (0.3 + 0.7 * 0.5**(age_days / half_life_days))`.
- Supersession requires overlapping normalized `file_paths` AND cosine similarity `>= similarity_threshold` (`0.72` default; `0.0` = file-path-only; falls back cleanly if vectors are absent on mocked inputs). Sets `superseded`, `superseded_by`, and banner-prefixed `display_text` while keeping raw `text` untouched; raw `vector` is stripped before returning.

## Hard Invariants (Never Break These)
- Never mix embeddings from different models in `memory_chunks`: `EMBEDDING_MODEL` is pinned in `embedder.py`, stored in Arrow schema metadata (`b"embedding_model"`), and checked by `verify_model_pin()`.
- Never emit or write raw transcript text without passing it through `redactor.redact_text()` first.
- Never break deterministic `chunk_id` hashing (`sha256(f"{source_agent}\x1f{session_id}\x1f{turn_index}\x1f{text}")`): re-indexing unchanged turns must skip 100% without calling `embed_texts`.
- Never write non-protocol output to `stdout` in `mcp_server.py`; log exclusively to `stderr`. Auto-ingest errors inside `recall()` are logged to `stderr` and never fail the query (guarded by `_ingest_lock`).
- Never touch real `~/.agent-mem`, `~/.claude`, `~/.claude-omniroute`, or `~/.gemini/antigravity/` inside `pytest`—all tests must use `tmp_path` and mocked fixtures (set `AGENT_MEM_AUTO_INGEST_TTL=0` or mock `_run_ingest`).
- Never commit real local session logs (`*.jsonl`), `.env`, or local DB/log artifacts (`*.db`, `*.lance`, `*.log`, `.agent-mem/`) to git.

## Gotchas & Windows-Specific Notes
- **`mcp<2` pin**: `mcp` 2.x removed `mcp.server.fastmcp` (renamed to `MCPServer`). Keep `mcp<2` (`1.30.0`) while using `from mcp.server.fastmcp import FastMCP`.
- **Claude Code log paths**: `default_claude_project_roots()` checks `$CLAUDE_CONFIG_DIR/projects`, `~/.claude/projects`, and `~/.claude-omniroute/projects`. Always prefer `sessionId` over `session_id` on resumed/forked `assistant` lines.
- **Antigravity storage**: Readable turns live in `%USERPROFILE%\.gemini\antigravity\conversation_summaries.db` (`conversations_fts`, opened `?mode=ro`). Slice `body.encode("utf-8")` by UTF-8 byte offsets, never `str` indices. Do not bypass read restrictions on `.system_generated\logs\transcript.jsonl`.
- **Timestamps & paths**: `normalize_utc_timestamp()` truncates >6 fractional digits and scales epoch nanoseconds. `normalize_file_path()` converts `\`→`/`, strips `./`, collapses `//`, and lowercases; table-wide newer-ref query slices `timestamp[:19]`.
- **LanceDB 0.42 FTS API**: Use `table.create_index("text", config=FTS(), replace=True)` (`create_fts_index` is deprecated) and `.where(..., prefilter=True)` on hybrid search.
- **Antigravity MCP config**: `%USERPROFILE%\.gemini\config\mcp_config.json`.
- **Redaction/path regexes**: `_ENV_SECRET_RE` uses `[ \t]*` (not `\s*`) so empty values do not eat the next line; contextual entropy redaction masks tokens `>= 20` chars with Shannon entropy `>= 4.2` bits/char near secret keywords while skipping UUIDs, hex SHAs, URLs, and file paths. `_BARE_FILE_RE` allows trailing sentence periods (`.env.`).
- **PowerShell 5.1 & cache**: Use `;` and `$LASTEXITCODE` (not `&&`/`||`). `fastembed` symlink warnings under `%LOCALAPPDATA%\Temp\fastembed_cache` are benign (`HF_HUB_DISABLE_SYMLINKS_WARNING=1` silences them).

## Definition of Done
- Every code change includes or updates `pytest` coverage in `tests/` using mocked fixtures/`tmp_path`.
- `uv run pytest` passes with zero failures before concluding.
- Both `CLAUDE.md` and `AGENTS.md` are updated (and kept identical) whenever a new module, parser, or CLI command is added.
