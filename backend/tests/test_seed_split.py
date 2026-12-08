"""End-to-end check on the seed's split lot using the real projection code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from domain import projection, review

SPLIT_SMALL = "VOL-SPLIT-SMALL"
SPLIT_BIG = "VOL-SPLIT-BIG"


def seed_split_proofs():
    rows = []
    for volume, count, start, typ in [(SPLIT_SMALL, 4, 60, "BS"), (SPLIT_BIG, 16, 30, "BB")]:
        for i in range(count):
            rows.append({
                "proof": f"PROOF-{typ}-{i:02}", "volume": volume,
                "midpoint": start + (i % 5) * 2, "spread": start + (i % 4) * 1.5,
                "horizon": 100 - start + (i % 3) * 3, "border": start + (i % 2) * 4 - 2,
            })
    return rows


def shares(proofs, alpha):
    previous = projection.BALANCE_ALPHA
    projection.BALANCE_ALPHA = alpha
    try:
        return review.run_review(proofs)
    finally:
        projection.BALANCE_ALPHA = previous


def main():
    proofs = seed_split_proofs()
    counts = review.Counter(row["volume"] for row in proofs)
    print("proof counts:", dict(counts))
    raw = shares(proofs, 0.0)
    balanced = shares(proofs, projection.BALANCE_ALPHA)
    print("raw first-choice shares     :", raw["first_choice_shares"], "gap", raw["first_choice_gap"])
    print("balanced first-choice shares:", balanced["first_choice_shares"], "gap", balanced["first_choice_gap"])
    assert balanced["frame_count"] == 300
    assert balanced["balanced_within_limit"] is True
    assert balanced["first_choice_gap"] <= projection.CHOICE_GAP_LIMIT
    assert balanced["eligible_frames"] >= 295
    assert balanced["eligible_frames"] + balanced["frames_without_candidate"] == 300
    # withheld frames are reported with their reason instead of a misleading choice
    assert sum(balanced["frame_guardrail_hits"].values()) == balanced["frames_without_candidate"]
    # balancing must never widen the share gap relative to raw ranking
    assert balanced["first_choice_gap"] <= raw["first_choice_gap"] + 1e-9
    # the small booklet must not be starved once balanced
    assert balanced["first_choice_shares"][SPLIT_SMALL] >= 0.30
    # every ranked row carries both readings and the read-back evidence
    sample = balanced["sample_readings"][0]["ranked"]
    for row in sample:
        assert {"distance", "balanced_distance", "eligible", "ineligible_reason"} <= set(row)
    print("out-of-range volume readings:", balanced["out_of_range_volume_readings"])
    print("frame guardrail hits        :", balanced["frame_guardrail_hits"])
    print("SEED SPLIT REVIEW OK")


if __name__ == "__main__":
    main()
