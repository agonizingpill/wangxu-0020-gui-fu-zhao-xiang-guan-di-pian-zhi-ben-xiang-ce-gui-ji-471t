"""Verify idempotent read-back behaviour without a live PostgreSQL server."""
import os
import sys
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "postgresql://u:p@localhost:5439/db")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("PROJECT_ID", "test")
os.environ.setdefault("JWT_SECRET", "0123456789abcdef0123456789abcdef")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from domain import match_sheets, routes_helpers
from domain import projection, review


class FakeCursor:
    def __init__(self, db, params):
        self.db, self.params = db, params

    def fetchone(self):
        return self.db._result(self.params)


class FakeConn:
    """Minimal stand-in honouring the SELECT / INSERT ... ON CONFLICT paths used."""

    def __init__(self, existing_sheets=None, existing_reviews=None, existing_jobs=None):
        self.sheets = existing_sheets or {}
        self.reviews = existing_reviews or {}
        self.jobs = existing_jobs or []
        self._last = None
        self.inserts = 0

    def execute(self, sql, params=()):
        text = " ".join(sql.split())
        if "FROM jobs WHERE kind" in text:
            kind, payload = params[0], params[1].obj
            match = [j for j in self.jobs if j["kind"] == kind
                     and j["payload"] == payload and j["status"] != "failed"]
            self._result_value = match[-1] if match else None
        elif text.startswith("INSERT INTO jobs"):
            self.inserts += 1
            row = {"id": len(self.jobs) + 1, "kind": params[0], "status": "queued"}
            self.jobs.append({**row, "payload": params[1].obj})
            self._result_value = row
        elif text.startswith("SELECT id,sleeve,frame"):  # existing match sheet lookup
            self._result_value = self.sheets.get((params[0], params[1]))
        elif text.startswith("INSERT INTO match_sheets"):
            self.inserts += 1
            key = (params[0], params[1])
            if key in self.sheets:  # ON CONFLICT DO NOTHING
                self._result_value = None
            else:
                row = {"id": 1, "sleeve": params[0], "frame": params[1],
                       "sample_count": params[2], "evidence": params[3].obj}
                self.sheets[key] = row
                self._result_value = row
        elif text.startswith("SELECT id,sleeve,accession"):  # existing review lookup
            self._result_value = self.reviews.get(params[0])
        elif text.startswith("INSERT INTO match_reviews"):
            self.inserts += 1
            sleeve = params[0]
            if sleeve in self.reviews:  # ON CONFLICT DO NOTHING
                self._result_value = None
            else:
                row = {"id": 1, "sleeve": sleeve, "accession": params[1],
                       "frame_count": params[2], "evidence": params[3].obj}
                self.reviews[sleeve] = row
                self._result_value = row
        else:  # owner sleeve lookups etc.
            self._result_value = {"sleeve": "FILM-SPLIT", "accession": "ACC-BAL",
                                  "can_rebind": True}
        return self

    def fetchone(self):
        return self._result_value

    def _result(self, params):
        return self._result_value


class Jsonb:
    def __init__(self, obj):
        self.obj = obj


# patch the Jsonb wrapper and DB-touching collaborators used by the module under test
match_sheets.Jsonb = Jsonb
routes_helpers.Jsonb = Jsonb


def patched_neighbors(query, proofs):
    return {"ranked": [], "training_sha256": "x"}


def patched_review(proofs):
    return {"frame_count": 300, "first_choice_shares": {}, "first_choice_gap": 0.0}


match_sheets.projection.neighbors = patched_neighbors
match_sheets.review.run_review = patched_review
match_sheets.contact_proofs.samples = lambda conn, accession: [{"proof": "P", "volume": "V"}]
match_sheets.negatives.find = lambda conn, sleeve, frame: {"sleeve": sleeve, "frame": frame}


def test_match_sheet_retry_reads_back_original():
    conn = FakeConn()
    first = match_sheets.run(conn, "FILM-SPLIT", 8)
    assert first["reused"] is False and conn.inserts == 1
    second = match_sheets.run(conn, "FILM-SPLIT", 8)
    assert second["reused"] is True
    assert second["id"] == first["id"]
    assert conn.inserts == 1  # no new sheet, no duplicate row


def test_match_sheet_conflict_race_reads_back():
    conn = FakeConn(existing_sheets={("FILM-SPLIT", 9): {"id": 42, "sleeve": "FILM-SPLIT",
                                                        "frame": 9, "sample_count": 20,
                                                        "evidence": {"ranked": []}}})
    # pre-existing row is returned on the initial SELECT path
    row = match_sheets.run(conn, "FILM-SPLIT", 9)
    assert row["reused"] is True and row["id"] == 42 and conn.inserts == 0


def test_review_retry_reads_back_original():
    conn = FakeConn()
    first = match_sheets.run_review(conn, "FILM-SPLIT")
    assert first["reused"] is False and conn.inserts == 1
    second = match_sheets.run_review(conn, "FILM-SPLIT")
    assert second["reused"] is True and second["id"] == first["id"] and conn.inserts == 1


def test_enqueue_reuses_open_job_but_retries_after_failure():
    conn = FakeConn()
    payload = {"sleeve": "FILM-SPLIT", "frame": 8}
    first = routes_helpers.reuse_or_enqueue(conn, "match_negative", payload)
    assert first["reused"] is False and conn.inserts == 1
    second = routes_helpers.reuse_or_enqueue(conn, "match_negative", payload)
    assert second["reused"] is True and second["id"] == first["id"] and conn.inserts == 1
    # a failed job does not block a fresh retry
    conn.jobs[0]["status"] = "failed"
    third = routes_helpers.reuse_or_enqueue(conn, "match_negative", payload)
    assert third["reused"] is False and third["id"] == 2 and conn.inserts == 2


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"PASS {name}")
    print("all idempotency checks passed")
