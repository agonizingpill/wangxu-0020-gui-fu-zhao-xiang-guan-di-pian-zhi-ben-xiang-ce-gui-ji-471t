"""Generate immutable donor-scoped contact proof comparisons."""
from psycopg.types.json import Jsonb

from core.errors import DomainError
from domain import collection, contact_proofs, negatives, projection, review


def run(conn, sleeve, frame):
    owner = collection.sleeve(conn, sleeve)
    existing = conn.execute(
        "SELECT id,sleeve,frame,sample_count,evidence FROM match_sheets WHERE sleeve=%s AND frame=%s",
        (sleeve, frame),
    ).fetchone()
    if existing is not None:
        existing["reused"] = True
        return existing
    negative = negatives.find(conn, sleeve, frame)
    indexed = contact_proofs.samples(conn, owner["accession"])
    evidence = projection.neighbors(negative, indexed)
    sheet = conn.execute(
        "INSERT INTO match_sheets(sleeve,frame,sample_count,evidence) VALUES (%s,%s,%s,%s) "
        "ON CONFLICT (sleeve,frame) DO NOTHING RETURNING id,sleeve,frame,sample_count,evidence",
        (sleeve, frame, len(indexed), Jsonb(evidence)),
    ).fetchone()
    if sheet is None:  # concurrent worker won the insert: read back the original sheet
        sheet = conn.execute(
            "SELECT id,sleeve,frame,sample_count,evidence FROM match_sheets WHERE sleeve=%s AND frame=%s",
            (sleeve, frame),
        ).fetchone()
        sheet["reused"] = True
    else:
        sheet["reused"] = False
    return sheet


def run_review(conn, sleeve):
    owner = collection.sleeve(conn, sleeve)
    existing = conn.execute(
        "SELECT id,sleeve,accession,frame_count,evidence FROM match_reviews WHERE sleeve=%s",
        (sleeve,),
    ).fetchone()
    if existing is not None:
        existing["reused"] = True
        return existing
    indexed = contact_proofs.samples(conn, owner["accession"])
    evidence = review.run_review(indexed)
    record = conn.execute(
        "INSERT INTO match_reviews(sleeve,accession,frame_count,evidence) VALUES (%s,%s,%s,%s) "
        "ON CONFLICT (sleeve) DO NOTHING RETURNING id,sleeve,accession,frame_count,evidence",
        (sleeve, owner["accession"], evidence["frame_count"], Jsonb(evidence)),
    ).fetchone()
    if record is None:  # concurrent worker won the review: read back the original record
        record = conn.execute(
            "SELECT id,sleeve,accession,frame_count,evidence FROM match_reviews WHERE sleeve=%s",
            (sleeve,),
        ).fetchone()
        record["reused"] = True
    else:
        record["reused"] = False
    return record


def find(conn, sheet):
    result = conn.execute("SELECT * FROM match_sheets WHERE id=%s", (sheet,)).fetchone()
    if result is None:
        raise DomainError(404, "Match sheet not found")
    return result


def find_review(conn, review_id):
    result = conn.execute("SELECT * FROM match_reviews WHERE id=%s", (review_id,)).fetchone()
    if result is None:
        raise DomainError(404, "Match review not found")
    return result


def require_candidate(sheet, volume):
    if not any(row["volume"] == volume and row["eligible"] for row in sheet["evidence"]["ranked"]):
        raise DomainError(409, "Album does not meet the contact-proof distance and residual limits")
