"""Domain-level checks for prior balancing, guardrails and the 300-frame review."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.errors import DomainError
from domain import projection, review


def make_proof(proof, volume, values):
    return {"proof": proof, "volume": volume,
            "midpoint": values[0], "spread": values[1], "horizon": values[2], "border": values[3]}


def cluster(volume, prefix, center, count, rng):
    return [make_proof(f"{prefix}-{i:02}", volume,
                       [min(100, max(0, c + rng.normal(0, 2.5))) for c in center])
            for i in range(count)]


def build_split(rng, small=4, big=16):
    proofs = cluster("VOL-SMALL", "PS", (60, 55, 35, 40), small, rng)
    proofs += cluster("VOL-BIG", "PB", (35, 40, 60, 55), big, rng)
    return proofs


def overlapping_split(rng, sep=3, scale=8, small=4, big=16):
    """Same print run in two booklets: overlapping clusters, four vs sixteen prints."""
    rows = []
    for vol, count, prefix, center in (
        ("VOL-SMALL", small, "PS", (50 - sep, 50, 50, 50)),
        ("VOL-BIG", big, "PB", (50 + sep, 50, 50, 50)),
    ):
        for i in range(count):
            values = [min(100, max(0, center[j] + rng.normal(0, scale))) for j in range(4)]
            rows.append(make_proof(f"{prefix}-{i:02}", vol, values))
    return rows


def test_balancing_keeps_both_readings_and_factor():
    rng = review.np.random.default_rng(7)
    proofs = build_split(rng)
    query = make_proof("Q-1", "VOL-SMALL", (58, 53, 37, 41))
    evidence = projection.neighbors(query, proofs)
    rows = evidence["ranked"]
    for row in rows:
        assert row["balance_factor"] == round((row["proof_count"] / 20) ** projection.BALANCE_ALPHA, 5)
        assert row["balanced_distance"] == round(row["distance"] * row["balance_factor"], 5)
        assert "distance" in row and "balanced_distance" in row  # raw and balanced both retained
    big = next(row for row in rows if row["volume"] == "VOL-BIG")
    small = next(row for row in rows if row["volume"] == "VOL-SMALL")
    assert big["proof_count"] == 16 and small["proof_count"] == 4
    # the big volume's raw-distance advantage is shrunk by its larger prior factor
    assert big["balance_factor"] > small["balance_factor"]


def test_balancing_reduces_a_real_prior_bias():
    # overlapping clusters, one volume holding four times as many proofs: raw
    # nearest-neighbour first choices favour the dense volume; balancing closes the gap
    rng = review.np.random.default_rng(7)
    proofs = overlapping_split(rng)

    def summary_with(alpha):
        original = projection.BALANCE_ALPHA
        projection.BALANCE_ALPHA = alpha
        try:
            return review.run_review(proofs)
        finally:
            projection.BALANCE_ALPHA = original

    raw = summary_with(0.0)
    balanced = summary_with(projection.BALANCE_ALPHA)
    assert raw["eligible_frames"] >= 290
    assert raw["first_choice_gap"] > projection.CHOICE_GAP_LIMIT  # the raw bias is real
    assert balanced["first_choice_gap"] <= projection.CHOICE_GAP_LIMIT
    assert balanced["first_choice_gap"] < raw["first_choice_gap"]


def test_review_three_hundred_frames_and_balance_gap():
    rng = review.np.random.default_rng(7)
    proofs = overlapping_split(rng)
    summary = review.run_review(proofs)
    assert summary["frame_count"] == 300
    assert summary["eligible_frames"] >= 290
    gap = summary["first_choice_gap"]
    assert gap <= projection.CHOICE_GAP_LIMIT, summary["first_choice_shares"]
    assert summary["balanced_within_limit"] is True
    assert set(summary["first_choice_shares"]) == {"VOL-BIG", "VOL-SMALL"}
    assert abs(sum(summary["first_choice_shares"].values()) -
               summary["eligible_frames"] / 300) < 0.02
    assert len(summary["sample_readings"]) == 20
    # determinism: same accession volumes produce the same seed and readings
    again = review.run_review(proofs)
    assert again["review_seed"] == summary["review_seed"]
    assert again["first_choice_shares"] == summary["first_choice_shares"]


def test_review_flags_unbalanced_when_alpha_neutralized():
    rng = review.np.random.default_rng(7)
    proofs = build_split(rng)
    original = projection.BALANCE_ALPHA
    projection.BALANCE_ALPHA = 0.0  # raw distances only: the 16-print volume dominates
    try:
        summary = review.run_review(proofs)
    finally:
        projection.BALANCE_ALPHA = original
    shares = summary["first_choice_shares"]
    if shares["VOL-BIG"] - shares["VOL-SMALL"] > projection.CHOICE_GAP_LIMIT:
        assert summary["balanced_within_limit"] is False


def test_volume_with_two_proofs_offers_no_candidate():
    rng = review.np.random.default_rng(11)
    proofs = build_split(rng, small=2, big=16)
    # bypass the API entry-point 409 to exercise the evaluation guardrail directly
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sample = np.asarray([projection.traits(row) for row in proofs], dtype=np.float64)
    scaler = StandardScaler().fit(sample)
    normalized = scaler.transform(sample)
    pca = PCA(n_components=2, svd_solver="full").fit(normalized)
    index = {
        "proofs": proofs,
        "counts": projection.Counter(row["volume"] for row in proofs),
        "scaler": scaler, "pca": pca, "projected": pca.transform(normalized),
        "fingerprint": "test",
    }
    query = make_proof("Q-2", "VOL-SMALL", (60, 55, 35, 40))
    evidence = projection.evaluate(index, query)
    small = next(row for row in evidence["ranked"] if row["volume"] == "VOL-SMALL")
    assert small["eligible"] is False
    assert small["ineligible_reason"] == "too_few_proofs"
    assert {"volume": "VOL-SMALL", "reason": "too_few_proofs"} in evidence["guarded_volumes"]


def test_tied_readings_are_withheld():
    # symmetric clusters around one midpoint: the query is exactly equidistant from
    # both volumes and otherwise inside every limit, so only the tie guard fires
    proofs = []
    for volume, prefix, midpoint in (("VOL-A", "PA", 60), ("VOL-B", "PB", 40)):
        for i in range(4):
            proofs.append(make_proof(f"{prefix}-{i:02}", volume,
                                     (midpoint, 46 + i * 2, 50, 50)))
    query = make_proof("Q-3", "VOL-A", (50, 50, 50, 50))
    evidence = projection.neighbors(query, proofs)
    assert len({row["distance"] for row in evidence["ranked"]}) == 1
    assert all(not row["eligible"] for row in evidence["ranked"])
    assert {row["ineligible_reason"] for row in evidence["ranked"]} == {"tied_reading"}
    assert {item["reason"] for item in evidence["guarded_volumes"]} == {"tied_reading"}


def test_entry_point_still_rejects_thin_index():
    rng = review.np.random.default_rng(3)
    proofs = build_split(rng, small=2, big=16)
    query = make_proof("Q-4", "VOL-SMALL", (60, 55, 35, 40))
    try:
        projection.neighbors(query, proofs)
    except DomainError as exc:
        assert exc.status == 409
    else:
        raise AssertionError("thin index must be rejected at the entry point")


def test_outside_limits_marked_not_eligible():
    rng = review.np.random.default_rng(5)
    proofs = build_split(rng)
    noise = make_proof("Q-5", "VOL-SMALL", (0, 100, 0, 100))  # far outside both clusters
    evidence = projection.neighbors(noise, proofs)
    assert all(not row["eligible"] for row in evidence["ranked"])
    assert all(row["ineligible_reason"] == "outside_limits" for row in evidence["ranked"])


def test_review_frames_deterministic_and_even():
    rng = review.np.random.default_rng(7)
    proofs = overlapping_split(rng)
    index = projection.fit_index(proofs)
    key = "VOL-BIG|VOL-SMALL"
    frames, labels = review.review_frames(proofs, key, index)
    counts = review.Counter(labels)
    assert len(frames) == 300
    assert counts == {"VOL-BIG": 150, "VOL-SMALL": 150}
    frames_again, labels_again = review.review_frames(proofs, key, index)
    assert frames == frames_again and labels == labels_again


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"PASS {name}")
    print("all domain checks passed")
