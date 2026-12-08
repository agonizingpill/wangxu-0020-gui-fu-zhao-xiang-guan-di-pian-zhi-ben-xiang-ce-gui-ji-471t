"""Queue contact-sheet extraction for one negative and read matching evidence."""
from fastapi import APIRouter, Depends

from core.access import allow
from core.db import transaction
from domain import collection, match_sheets, negatives
from domain.routes_helpers import reuse_or_enqueue

router = APIRouter(tags=["Album candidates"])


@router.post("/sleeves/{sleeve}/negatives/{frame}/match", status_code=202)
def queue(sleeve: str, frame: int, _actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        negatives.find(conn, sleeve, frame)
        return reuse_or_enqueue(conn, "match_negative", {"sleeve": sleeve, "frame": frame})


@router.post("/sleeves/{sleeve}/match-review", status_code=202)
def queue_review(sleeve: str, _actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        collection.sleeve(conn, sleeve)
        return reuse_or_enqueue(conn, "match_review", {"sleeve": sleeve})


@router.get("/match-sheets/{sheet}")
def detail(sheet: int, _actor=Depends(allow())):
    with transaction() as conn:
        return match_sheets.find(conn, sheet)


@router.get("/match-reviews/{review_id}")
def review_detail(review_id: int, _actor=Depends(allow())):
    with transaction() as conn:
        return match_sheets.find_review(conn, review_id)
