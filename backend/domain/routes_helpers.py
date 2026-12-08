"""Idempotent job enqueueing: the same frame retry re-reads its original job."""
from core.jobs import enqueue
from psycopg.types.json import Jsonb


def reuse_or_enqueue(conn, kind: str, payload: dict) -> dict:
    existing = conn.execute(
        "SELECT id, kind, status FROM jobs WHERE kind=%s AND payload=%s AND status <> 'failed' "
        "ORDER BY id DESC LIMIT 1",
        (kind, Jsonb(payload)),
    ).fetchone()
    if existing is not None:
        existing["reused"] = True
        return existing
    queued = enqueue(conn, kind, payload)
    queued["reused"] = False
    return queued
