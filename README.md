<div align="center">

# chronomem-mcp

**Local-first cross-agent shared memory for Claude Code and Antigravity — with temporal decay and semantic-gated supersession.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastMCP](https://img.shields.io/badge/MCP-FastMCP_stdio-111827?style=flat-square)](agent_mem/mcp_server.py)
[![LanceDB](https://img.shields.io/badge/storage-LanceDB_hybrid-E8590C?style=flat-square)](agent_mem/store.py)
[![Local-First](https://img.shields.io/badge/privacy-local--first-2EA44F?style=flat-square)](#architecture)
[![Tests](https://img.shields.io/badge/tests-37_passing-2EA44F?style=flat-square)](tests/)

_Package &amp; CLI entrypoint: `agent-mem-mcp` (Python module: `agent_mem`). Zero cloud LLMs._

</div>

![chronomem-mcp terminal demo](assets/terminal-demo.svg)

<p align="center"><sub>Illustrative recall output: even with a higher raw RRF score (<code>0.0328</code> vs. <code>0.0323</code>), the stale decision is decayed to <code>0.0119</code> and flagged with <code>[SUPERSEDED by ...]</code>.</sub></p>

## Architecture

```mermaid
flowchart LR
    A["Claude Code (.jsonl)<br/>& Antigravity Logs"] --> B["Parsers<br/>+ Regex/Entropy Redactor"]
    B --> C["SHA-256 Dedupe<br/>+ BAAI/bge-small-en-v1.5"]
    C --> D["LanceDB<br/>(Hybrid Vector + BM25 + RRF)"]
    D --> E["Temporal Decay<br/>+ Semantic-Gated Supersession<br/>(cos >= 0.72)"]
    E --> F["FastMCP stdio<br/>(recall / get_turns / ingest_now)"]
    F --> G["Cross-Agent Clients"]
```

- **Zero-cost re-indexing:** Deterministic SHA-256 `chunk_id` skips unchanged turns before calling `fastembed`.
- **Redaction before storage:** Regex patterns (`sk-`, `AIza`, `ghp_`, `AKIA`, `Bearer`, `.env` assignments) plus contextual Shannon entropy checks (`>= 20` chars, `>= 4.2` bits/char) mask secrets with `[REDACTED]`.
- **Semantic-gated supersession:** Older turns are flagged `[SUPERSEDED by ...]` only when they share normalized `file_paths` **and** have cosine similarity `>= 0.72` with a strictly newer turn — leaving raw `text` untouched and stripping vectors from MCP responses.

## Benchmark

Output from `uv run python eval_temporal.py`:

### Vanilla vs. File-Path-Only vs. Semantic-Gated Benchmark (15 positive + 10 adversarial negative scenarios, 50 chunks, top_k=5)

| Method | Top-1 Current-Decision Accuracy (@5) | MRR (@5) | Supersession Precision | Supersession Recall | Adversarial FP Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla (no decay, no supersession) | 0.0% | 0.456 | 0.0% (0/0) | 0.0% (0/225) | 0.0% (0/10) |
| File-Path-Only Supersession (threshold=0.0) | 93.3% | 0.967 | 60.0% (225/375) | 100.0% (225/225) | 100.0% (10/10) |
| Semantic-Gated Temporal + Supersession (threshold=0.72) | 93.3% | 0.967 | 86.7% (195/225) | 86.7% (195/225) | 20.0% (2/10) |

_Note: Supersession Precision/Recall and Adversarial FP Rate are audited across the full ranked pool (top_k=50) so suppressed stale turns are included._

- **Top-1 accuracy:** jumps from **0.0%** to **93.3%** (MRR **0.456** → **0.967**) by ranking current decisions ahead of stale higher-BM25 turns.
- **Adversarial false positives:** drop from **100.0%** (10/10) under file-path-only matching down to **20.0%** (2/10) with semantic gating (`threshold=0.72`), lifting precision from **60.0%** to **86.7%**.

## Quickstart

```powershell
uv sync
uv run pytest
uv run ingest-check
uv run index-and-query --query "database migration decision"
uv run python eval_temporal.py
```

## Exposed MCP Tools (`stdio` transport)

| Tool | Signature | Purpose |
| --- | --- | --- |
| `recall` | `recall(query, top_k=5, source_agent=None, temporal_decay=True, flag_superseded=True)` | Hybrid vector + BM25 search with RRF reranking, optional temporal decay, and semantic-gated supersession banners (`cos >= 0.72`). |
| `get_turns` | `get_turns(session_id, start_turn, end_turn)` | Exact verbatim turns in `[start_turn, end_turn]` for provenance drill-down. |
| `ingest_now` | `ingest_now()` | Incrementally ingests local Claude Code and Antigravity transcripts; returns `{"added": int, "skipped": int}`. |

## Setup

<details>
<summary><strong>Claude Code</strong> (CLI or JSON config)</summary>

CLI:

```powershell
claude mcp add agent-mem -- uv --directory /path/to/chronomem-mcp run agent-mem-mcp
```

Or add to `~/.claude.json` (or project `.mcp.json`):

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

</details>

<details>
<summary><strong>Antigravity</strong> (<code>mcp_config.json</code>)</summary>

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

Replace `/path/to/chronomem-mcp` with the path where you cloned the repository.

</details>

<details>
<summary><strong>Automatic Ingestion &amp; Claude Code Stop Hook</strong></summary>

`recall()` automatically triggers an incremental ingest before querying when the last successful ingest is older than `AGENT_MEM_AUTO_INGEST_TTL` seconds (default: `60`). It is guarded by a thread lock so concurrent calls do not double-ingest, and errors are logged to `stderr` only so `recall()` never crashes if a log source is missing or locked.

- Set `AGENT_MEM_AUTO_INGEST_TTL=0` to disable auto-ingest on `recall()`.
- Optional silent `Stop` hook in `~/.claude/settings.json`:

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

</details>

## Configuration

| Environment Variable | Default | Description |
| --- | --- | --- |
| `AGENT_MEM_DB_PATH` | `~/.agent-mem/lancedb` | Primary LanceDB storage directory override. |
| `AGENT_MEM_LANCEDB_DIR` | `~/.agent-mem/lancedb` | Fallback LanceDB storage directory override. |
| `AGENT_MEM_AUTO_INGEST_TTL` | `60` | Seconds between automatic incremental ingests on `recall()` (`0` disables). |
