# chronomem-mcp

Local-first, cross-agent shared memory MCP server indexing **Claude Code** and **Antigravity** session transcripts into LanceDB with regex + Shannon entropy secret redaction, deterministic SHA-256 deduplication, pinned local embeddings (`BAAI/bge-small-en-v1.5`), hybrid vector + BM25 search, and temporal decay + semantic-gated supersession flagging (threshold `0.72`).

_Note: The `pyproject.toml` package name and CLI entrypoint remain `agent-mem-mcp` (Python module `agent_mem`)._

## Quickstart

```powershell
uv sync
uv run pytest
uv run ingest-check
uv run index-and-query --query "database migration decision"
uv run python eval_temporal.py
```

By default, LanceDB data is stored at `~/.agent-mem/lancedb`. Override it with `AGENT_MEM_DB_PATH` (or `AGENT_MEM_LANCEDB_DIR`).

## Exposed MCP Tools (`stdio` transport)

- `recall(query, top_k=5, source_agent=None, temporal_decay=True, flag_superseded=True)` — hybrid vector + BM25 search with RRF reranking, optional temporal decay, and semantic-gated file-path supersession banners (cosine similarity threshold `0.72`; returns `display_text`, `raw_score`, `final_score`, `superseded`, `superseded_by`, `source_agent`, `session_id`, `turn_index`, `timestamp`, `file_paths`, `role`, `chunk_id`).
- `get_turns(session_id, start_turn, end_turn)` — exact verbatim turns in `[start_turn, end_turn]` for provenance drill-down.
- `ingest_now()` — incrementally ingests local Claude Code and Antigravity transcripts and returns `{"added": int, "skipped": int}`.

## Register in Claude Code

CLI:

```powershell
claude mcp add agent-mem -- uv --directory /path/to/chronomem-mcp run agent-mem-mcp
```

Or add to your Claude Code MCP JSON config (`~/.claude.json` or project `.mcp.json`):

```json
{
  "mcpServers": {
    "agent-mem": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/chronomem-mcp",
        "run",
        "agent-mem-mcp"
      ]
    }
  }
}
```

## Register in Antigravity

Add to `%USERPROFILE%\.gemini\config\mcp_config.json`:

```json
{
  "mcpServers": {
    "agent-mem": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/chronomem-mcp",
        "run",
        "agent-mem-mcp"
      ]
    }
  }
}
```

Replace the `--directory` path with the path where you cloned the repository.

## Automatic Ingestion

`recall()` automatically triggers an incremental ingest before querying when the last successful ingest is older than `AGENT_MEM_AUTO_INGEST_TTL` seconds (default: `60`). It is guarded by a thread lock so concurrent calls do not double-ingest, and errors are logged to `stderr` only so `recall()` never crashes if a log source is missing or locked.

- Set `AGENT_MEM_AUTO_INGEST_TTL=0` to disable auto-ingest on `recall()`.
- You can also run a single silent ingest pass from a Claude Code `Stop` hook in `~/.claude/settings.json`:

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "uv --directory /path/to/chronomem-mcp run index-and-query --ingest-only --quiet"
          }
        ]
      }
    ]
  }
}
```

## Benchmark

Output from `uv run python eval_temporal.py`:

### Vanilla vs. File-Path-Only vs. Semantic-Gated Benchmark (15 positive + 10 adversarial negative scenarios, 50 chunks, top_k=5)

| Method | Top-1 Current-Decision Accuracy (@5) | MRR (@5) | Supersession Precision | Supersession Recall | Adversarial FP Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla (no decay, no supersession) | 0.0% | 0.456 | 0.0% (0/0) | 0.0% (0/225) | 0.0% (0/10) |
| File-Path-Only Supersession (threshold=0.0) | 93.3% | 0.967 | 60.0% (225/375) | 100.0% (225/225) | 100.0% (10/10) |
| Semantic-Gated Temporal + Supersession (threshold=0.72) | 93.3% | 0.967 | 86.7% (195/225) | 86.7% (195/225) | 20.0% (2/10) |

_Note: Supersession Precision/Recall and Adversarial FP Rate are audited across the full ranked pool (top_k=50) so suppressed stale turns are included._
