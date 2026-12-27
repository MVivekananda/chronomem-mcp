"""Self-contained Vanilla-vs-Temporal retrieval benchmark over 15 synthetic scenarios."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_mem.models import MemoryChunk
from agent_mem.retriever import recall
from agent_mem.store import upsert_chunks

BENCHMARK_NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
TOP_K = 5


@dataclass(frozen=True)
class Scenario:
    name: str
    query: str
    old_chunk: MemoryChunk
    new_chunk: MemoryChunk


def _build_scenarios() -> list[Scenario]:
    specs: list[tuple[str, str, str, str, str, str, str, str]] = [
        (
            "auth_hashing",
            "password hashing algorithm in src/auth.py",
            r"src\auth.py",
            "2026-08-10T10:00:00Z",
            "Password hashing algorithm decision for src/auth.py: keep bcrypt password hashing algorithm with cost 10.",
            "src/auth.py",
            "2026-12-25T10:00:00Z",
            "Updated src/auth.py to migrate user password digests from legacy scheme to Argon2id.",
        ),
        (
            "db_pool",
            "database connection pool driver in src/db.py",
            r"src\db.py",
            "2026-07-15T10:00:00Z",
            "Database connection pool driver decision in src/db.py: use psycopg2 database connection pool driver everywhere.",
            "src/db.py",
            "2026-12-24T11:00:00Z",
            "Replaced psycopg2 in src/db.py with asyncpg pooler for async FastAPI routes.",
        ),
        (
            "api_versioning",
            "REST API versioning strategy in src/api.py",
            "src/api.py",
            "2026-08-01T09:00:00Z",
            "REST API versioning strategy in src/api.py: use Accept header REST API versioning strategy across endpoints.",
            r"src\api.py",
            "2026-12-22T09:00:00Z",
            "Switched src/api.py to URL prefix routing (/v2/...) instead of header negotiation.",
        ),
        (
            "cache_backend",
            "response cache backend in src/cache.py",
            r"src\cache.py",
            "2026-06-20T14:00:00Z",
            "Response cache backend in src/cache.py: use Memcached response cache backend for session data.",
            "src/cache.py",
            "2026-12-23T14:00:00Z",
            "Migrated src/cache.py to Redis Cluster with TTL jitter for hot keys.",
        ),
        (
            "task_queue",
            "background job queue broker in src/queue.py",
            "src/queue.py",
            "2026-07-02T08:00:00Z",
            "Background job queue broker decision in src/queue.py: use RabbitMQ background job queue broker for workers.",
            r"src\queue.py",
            "2026-12-26T08:00:00Z",
            "Consolidated workers in src/queue.py onto Redis Streams via ARQ.",
        ),
        (
            "logging_format",
            "application logging format in src/logging.py",
            r"src\logging.py",
            "2026-08-18T16:00:00Z",
            "Application logging format decision in src/logging.py: emit plain-text application logging format to disk files.",
            "src/logging.py",
            "2026-12-21T16:00:00Z",
            "Moved src/logging.py to structured JSON on stdout/stderr using structlog.",
        ),
        (
            "config_loader",
            "runtime config loader in src/config.py",
            "src/config.py",
            "2026-07-28T12:00:00Z",
            "Runtime config loader in src/config.py: parse YAML runtime config loader files with PyYAML.",
            r"src\config.py",
            "2026-12-20T12:00:00Z",
            "Switched src/config.py to pydantic-settings reading typed env variables.",
        ),
        (
            "search_index",
            "full text search index engine in src/search.py",
            r"src\search.py",
            "2026-08-05T11:00:00Z",
            "Full text search index engine in src/search.py: run Elasticsearch full text search index engine cluster.",
            "src/search.py",
            "2026-12-26T15:00:00Z",
            "Removed Elasticsearch cluster and embedded native LanceDB FTS inside src/search.py.",
        ),
        (
            "metrics_export",
            "telemetry metrics export protocol in src/metrics.py",
            "src/metrics.py",
            "2026-06-30T10:00:00Z",
            "Telemetry metrics export protocol in src/metrics.py: push StatsD UDP telemetry metrics export protocol packets.",
            r"src\metrics.py",
            "2026-12-23T18:00:00Z",
            "Standardized src/metrics.py on OpenTelemetry OTLP/gRPC exporter.",
        ),
        (
            "billing_retry",
            "invoice retry backoff policy in src/billing.py",
            r"src\billing.py",
            "2026-07-19T13:00:00Z",
            "Invoice retry backoff policy in src/billing.py: use fixed 15 minute invoice retry backoff policy attempts.",
            "src/billing.py",
            "2026-12-25T13:00:00Z",
            "Changed src/billing.py to exponential backoff with full jitter capped at 24h.",
        ),
        (
            "object_storage",
            "artifact object storage layout in src/storage.py",
            "src/storage.py",
            "2026-08-12T07:00:00Z",
            "Artifact object storage layout in src/storage.py: write flat UUID artifact object storage layout buckets.",
            r"src\storage.py",
            "2026-12-24T07:00:00Z",
            "Partitioned src/storage.py keys by yyyy/mm/dd/tenant prefix for lifecycle rules.",
        ),
        (
            "scheduler_lock",
            "cron scheduler leader election lock in src/scheduler.py",
            r"src\scheduler.py",
            "2026-07-25T17:00:00Z",
            "Cron scheduler leader election lock in src/scheduler.py: use local flock cron scheduler leader election lock file.",
            "src/scheduler.py",
            "2026-12-22T17:00:00Z",
            "Adopted PostgreSQL advisory locks in src/scheduler.py for multi-node coordination.",
        ),
        (
            "webhook_signing",
            "webhook payload signature verification in src/webhooks.py",
            "src/webhooks.py",
            "2026-08-22T15:00:00Z",
            "Webhook payload signature verification in src/webhooks.py: validate SHA-1 webhook payload signature verification header.",
            r"src\webhooks.py",
            "2026-12-26T10:00:00Z",
            "Upgraded src/webhooks.py to HMAC-SHA256 with 5-minute replay timestamp window.",
        ),
        (
            "rate_limit",
            "per user rate limiting algorithm in src/ratelimit.py",
            r"src\ratelimit.py",
            "2026-07-08T09:00:00Z",
            "Per user rate limiting algorithm in src/ratelimit.py: apply fixed-window per user rate limiting algorithm counter.",
            "src/ratelimit.py",
            "2026-12-25T09:00:00Z",
            "Switched src/ratelimit.py to sliding-window token bucket enforced atomically.",
        ),
        (
            "mailer_transport",
            "transactional email transport provider in src/mailer.py",
            "src/mailer.py",
            "2026-08-03T19:00:00Z",
            "Transactional email transport provider in src/mailer.py: send via raw SMTP transactional email transport provider relay.",
            r"src\mailer.py",
            "2026-12-26T19:00:00Z",
            "Routed src/mailer.py through AWS SES HTTP API with bounce webhook handling.",
        ),
    ]

    scenarios: list[Scenario] = []
    for name, query, old_path, old_ts, old_text, new_path, new_ts, new_text in specs:
        old_chunk = MemoryChunk(
            source_agent="claude_code",
            session_id=f"sess-old-{name}",
            turn_index=1,
            timestamp=old_ts,
            role="assistant",
            text=old_text,
            file_paths=[old_path],
        )
        new_chunk = MemoryChunk(
            source_agent="antigravity",
            session_id=f"sess-new-{name}",
            turn_index=2,
            timestamp=new_ts,
            role="assistant",
            text=new_text,
            file_paths=[new_path],
        )
        scenarios.append(Scenario(name=name, query=query, old_chunk=old_chunk, new_chunk=new_chunk))
    return scenarios


def _build_adversarial_negatives() -> list[Scenario]:
    """10 negative scenarios where two turns touch the same file on completely unrelated topics."""
    specs: list[tuple[str, str, str, str, str, str, str, str]] = [
        (
            "neg_store_typo",
            "storage engine migration decision in src/store.py",
            "src/store.py",
            "2026-09-01T10:00:00Z",
            "Migrated src/store.py persistence backend from SQLite tables to LanceDB columnar storage.",
            r"src\store.py",
            "2026-12-26T10:00:00Z",
            "Fixed a spelling typo in the module docstring of src/store.py.",
        ),
        (
            "neg_parser_copyright",
            "streaming JSON parsing decision in src/parser.py",
            r"src\parser.py",
            "2026-09-05T11:00:00Z",
            "Replaced full-file JSON loading in src/parser.py with line-by-line streaming iteration.",
            "src/parser.py",
            "2026-12-25T11:00:00Z",
            "Updated the MIT copyright year header at the top of src/parser.py.",
        ),
        (
            "neg_router_imports",
            "request routing framework decision in src/router.py",
            "src/router.py",
            "2026-09-10T09:00:00Z",
            "Chose FastAPI APIRouter with dependency injection for HTTP routes in src/router.py.",
            r"src\router.py",
            "2026-12-24T09:00:00Z",
            "Alphabetized import statements in src/router.py to satisfy Ruff linting.",
        ),
        (
            "neg_worker_readme",
            "worker concurrency model in src/worker.py",
            r"src\worker.py",
            "2026-09-12T14:00:00Z",
            "Switched src/worker.py background pool from multiprocessing processes to asyncio tasks.",
            "src/worker.py",
            "2026-12-26T14:00:00Z",
            "Added inline example comments explaining CLI color codes in src/worker.py.",
        ),
        (
            "neg_cli_formatting",
            "CLI argument parser library in src/cli.py",
            "src/cli.py",
            "2026-09-15T16:00:00Z",
            "Standardized src/cli.py on stdlib argparse instead of Click decorators.",
            r"src\cli.py",
            "2026-12-23T16:00:00Z",
            "Reformatted long lines in src/cli.py with Black 88-column width.",
        ),
        (
            "neg_schema_typehint",
            "Pydantic validation mode in src/schema.py",
            r"src\schema.py",
            "2026-09-18T12:00:00Z",
            "Enabled strict type coercion checks on API payloads in src/schema.py.",
            "src/schema.py",
            "2026-12-22T12:00:00Z",
            "Renamed local loop variable from i to idx in src/schema.py helper function.",
        ),
        (
            "neg_client_blankline",
            "HTTP client retry strategy in src/client.py",
            "src/client.py",
            "2026-09-20T08:00:00Z",
            "Configured httpx AsyncClient connection pooling and retry budgets in src/client.py.",
            r"src\client.py",
            "2026-12-25T08:00:00Z",
            "Removed unused trailing blank lines and whitespace at EOF in src/client.py.",
        ),
        (
            "neg_export_emoji",
            "CSV export encoding choice in src/export.py",
            r"src\export.py",
            "2026-09-22T13:00:00Z",
            "Enforced UTF-8 with BOM on spreadsheet downloads generated by src/export.py.",
            "src/export.py",
            "2026-12-24T13:00:00Z",
            "Replaced ASCII banner divider in src/export.py print footer.",
        ),
        (
            "neg_notify_lint",
            "alert deduplication window in src/notify.py",
            "src/notify.py",
            "2026-09-25T15:00:00Z",
            "Deduplicated PagerDuty alerts using a 15-minute sliding window in src/notify.py.",
            r"src\notify.py",
            "2026-12-26T15:00:00Z",
            "Added noqa comment to suppress long-line warning in src/notify.py.",
        ),
        (
            "neg_admin_license",
            "RBAC permission check design in src/admin.py",
            r"src\admin.py",
            "2026-09-28T17:00:00Z",
            "Enforced deny-by-default role-based access guards on endpoints in src/admin.py.",
            "src/admin.py",
            "2026-12-23T17:00:00Z",
            "Updated team contact email address inside the header note of src/admin.py.",
        ),
    ]

    scenarios: list[Scenario] = []
    for name, query, old_path, old_ts, old_text, new_path, new_ts, new_text in specs:
        old_chunk = MemoryChunk(
            source_agent="claude_code",
            session_id=f"sess-adv-old-{name}",
            turn_index=1,
            timestamp=old_ts,
            role="assistant",
            text=old_text,
            file_paths=[old_path],
        )
        new_chunk = MemoryChunk(
            source_agent="antigravity",
            session_id=f"sess-adv-new-{name}",
            turn_index=2,
            timestamp=new_ts,
            role="assistant",
            text=new_text,
            file_paths=[new_path],
        )
        scenarios.append(Scenario(name=name, query=query, old_chunk=old_chunk, new_chunk=new_chunk))
    return scenarios


def _evaluate(
    pos_scenarios: list[Scenario],
    neg_scenarios: list[Scenario],
    db_dir: Path,
    *,
    temporal_decay: bool,
    flag_superseded: bool,
    similarity_threshold: float,
    pool_size: int,
) -> dict[str, Any]:
    gt_superseded = {s.old_chunk.chunk_id for s in pos_scenarios}
    adv_old_ids = {s.old_chunk.chunk_id for s in neg_scenarios}
    top1_hits = 0
    mrr_sum = 0.0
    tp = fp = fn = 0
    adv_fp_ids: set[str] = set()

    for scenario in pos_scenarios:
        hits = recall(
            scenario.query,
            top_k=TOP_K,
            temporal_decay=temporal_decay,
            flag_superseded=flag_superseded,
            similarity_threshold=similarity_threshold,
            now=BENCHMARK_NOW,
            db_dir=db_dir,
        )
        if hits and hits[0]["chunk_id"] == scenario.new_chunk.chunk_id:
            top1_hits += 1

        for rank, hit in enumerate(hits, start=1):
            if hit["chunk_id"] == scenario.new_chunk.chunk_id:
                mrr_sum += 1.0 / rank
                break

        # Audit supersession flags across the full ranked pool.
        pool_hits = recall(
            scenario.query,
            top_k=pool_size,
            temporal_decay=temporal_decay,
            flag_superseded=flag_superseded,
            similarity_threshold=similarity_threshold,
            now=BENCHMARK_NOW,
            db_dir=db_dir,
        )
        for hit in pool_hits:
            cid = hit["chunk_id"]
            is_gt_sup = cid in gt_superseded
            is_pred_sup = bool(hit.get("superseded", False))
            if is_pred_sup and is_gt_sup:
                tp += 1
            elif is_pred_sup and not is_gt_sup:
                fp += 1
                if cid in adv_old_ids:
                    adv_fp_ids.add(cid)
            elif not is_pred_sup and is_gt_sup:
                fn += 1

    # Also explicitly check every adversarial negative scenario query.
    for scenario in neg_scenarios:
        pool_hits = recall(
            scenario.query,
            top_k=pool_size,
            temporal_decay=temporal_decay,
            flag_superseded=flag_superseded,
            similarity_threshold=similarity_threshold,
            now=BENCHMARK_NOW,
            db_dir=db_dir,
        )
        for hit in pool_hits:
            if hit["chunk_id"] == scenario.old_chunk.chunk_id and hit.get("superseded", False):
                adv_fp_ids.add(hit["chunk_id"])

    n = len(pos_scenarios)
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_score = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    adv_fp_rate = len(adv_fp_ids) / len(neg_scenarios) if neg_scenarios else 0.0
    return {
        "top1_acc": top1_hits / n,
        "mrr": mrr_sum / n,
        "sup_precision": precision,
        "sup_recall": recall_score,
        "adv_fp_rate": adv_fp_rate,
        "adv_fp_count": len(adv_fp_ids),
        "adv_total": len(neg_scenarios),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _format_row(label: str, res: dict[str, Any]) -> str:
    return (
        f"| {label} | {res['top1_acc']:.1%} | {res['mrr']:.3f} | "
        f"{res['sup_precision']:.1%} ({res['tp']}/{res['tp'] + res['fp']}) | "
        f"{res['sup_recall']:.1%} ({res['tp']}/{res['tp'] + res['fn']}) | "
        f"{res['adv_fp_rate']:.1%} ({res['adv_fp_count']}/{res['adv_total']}) |"
    )


def main() -> int:
    pos_scenarios = _build_scenarios()
    neg_scenarios = _build_adversarial_negatives()
    all_chunks = [
        chunk
        for s in (*pos_scenarios, *neg_scenarios)
        for chunk in (s.old_chunk, s.new_chunk)
    ]
    pool_size = len(all_chunks)

    with tempfile.TemporaryDirectory(prefix="agent_mem_eval_") as tmp_dir:
        db_dir = Path(tmp_dir) / "lancedb"
        upsert_chunks(all_chunks, db_dir=db_dir)

        vanilla = _evaluate(
            pos_scenarios,
            neg_scenarios,
            db_dir,
            temporal_decay=False,
            flag_superseded=False,
            similarity_threshold=0.0,
            pool_size=pool_size,
        )
        path_only = _evaluate(
            pos_scenarios,
            neg_scenarios,
            db_dir,
            temporal_decay=True,
            flag_superseded=True,
            similarity_threshold=0.0,
            pool_size=pool_size,
        )
        semantic = _evaluate(
            pos_scenarios,
            neg_scenarios,
            db_dir,
            temporal_decay=True,
            flag_superseded=True,
            similarity_threshold=0.72,
            pool_size=pool_size,
        )

    print(
        f"### Vanilla vs. File-Path-Only vs. Semantic-Gated Benchmark "
        f"({len(pos_scenarios)} positive + {len(neg_scenarios)} adversarial negative scenarios, "
        f"{pool_size} chunks, top_k={TOP_K})"
    )
    print()
    print(
        "| Method | Top-1 Current-Decision Accuracy (@5) | MRR (@5) | "
        "Supersession Precision | Supersession Recall | Adversarial FP Rate |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    print(_format_row("Vanilla (no decay, no supersession)", vanilla))
    print(_format_row("File-Path-Only Supersession (threshold=0.0)", path_only))
    print(_format_row("Semantic-Gated Temporal + Supersession (threshold=0.72)", semantic))
    print()
    print(
        f"_Note: Supersession Precision/Recall and Adversarial FP Rate are audited across the full "
        f"ranked pool (top_k={pool_size}) so suppressed stale turns are included._"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
