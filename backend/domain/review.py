"""Three-hundred-frame same-accession review that checks the candidate balance.

The original order entry point rebuilds 300 synthetic review frames from the known
contact proofs of the donor accession (each volume contributes an equal share, so the
true first-choice distribution is uniform across albums).  Every frame runs through
the same guarded, prior-balanced ranking as a real match sheet and the review keeps
the full first-choice tally so a curator can read back why balancing was accepted or
flagged.
"""
from collections import Counter
from hashlib import sha256

import numpy as np

from domain import projection
from domain.negatives import DESCRIPTORS


def _seed(accession):
    digest = sha256(accession.encode()).hexdigest()
    return int(digest[:16], 16)


def review_frames(proofs, volume_key, index=None):
    """Deterministically build 300 frames, evenly split across source volumes.

    Frames are rebuilt inside the fitted two-axis projection space by jittering a
    known proof's projected point and mapping it back to the four raw descriptors.
    They therefore share the real print run's geometry (reconstruction residual near
    zero) instead of injecting noise into the two discarded axes, which the model is
    designed to reject.
    """
    by_volume = {}
    for row in proofs:
        by_volume.setdefault(row["volume"], []).append(row)
    volumes = sorted(by_volume)
    base, extra = divmod(projection.REVIEW_FRAMES, len(volumes))
    rng = np.random.default_rng(_seed(volume_key))
    if index is None:
        index = projection.fit_index(proofs)
    projected = {
        ref["proof"]: point
        for ref, point in zip(index["proofs"], index["projected"], strict=True)
    }
    frames, labels = [], []
    for position, volume in enumerate(volumes):
        count = base + (1 if position < extra else 0)
        references = by_volume[volume]
        picks = rng.integers(0, len(references), size=count)
        jitter = rng.normal(0.0, 0.6, size=(count, 2))
        for pick, shift in zip(picks, jitter, strict=True):
            source = references[int(pick)]
            moved = projected[source["proof"]] + shift
            raw = index["scaler"].inverse_transform(index["pca"].inverse_transform(moved.reshape(1, -1)))[0]
            frames.append({
                "capture_ref": f"REVIEW-{volume}-{len(frames) + 1:03}",
                **{name: float(np.clip(raw[i], 0, 100)) for i, name in enumerate(DESCRIPTORS)},
            })
            labels.append(volume)
    return frames, labels


def run_review(proofs):
    """Return the review frames' balance summary and a sample of the readings."""
    index = projection.fit_index(proofs)
    volume_key = "|".join(sorted({r["volume"] for r in proofs}))
    frames, labels = review_frames(proofs, volume_key, index)
    ranked_frames = projection.evaluate_batch(index, frames)
    votes = Counter()
    eligible_frames = 0
    frame_guards = Counter()   # reasons that left a whole frame without a first choice
    out_of_range = 0           # per-volume readings rejected by distance/residual limits
    for ranked in ranked_frames:
        reasons = {row["ineligible_reason"] for row in ranked if row["ineligible_reason"] is not None}
        out_of_range += sum(1 for row in ranked if row["ineligible_reason"] == "outside_limits")
        first_eligible = next((row for row in ranked if row["eligible"]), None)
        if first_eligible is not None:  # withheld frames produce no misleading first choice
            eligible_frames += 1
            votes[first_eligible["volume"]] += 1
        else:
            for reason in reasons:
                frame_guards[reason] += 1
    total = len(frames)
    volumes = sorted({r["volume"] for r in proofs})
    shares = {volume: round(votes[volume] / total, 5) for volume in volumes}
    gap = round(max(shares.values()) - min(shares.values()), 5) if shares else 0.0
    sample = []
    for position in range(min(20, total)):
        ranked = ranked_frames[position]
        first_eligible = next((row for row in ranked if row["eligible"]), None)
        sample.append({
            "frame": position + 1,
            "source_volume": labels[position],
            "first_choice": first_eligible["volume"] if first_eligible else None,
            "eligible": first_eligible is not None,
            "ranked": [
                {"volume": row["volume"], "distance": row["distance"],
                 "balanced_distance": row["balanced_distance"], "eligible": row["eligible"],
                 "ineligible_reason": row["ineligible_reason"]}
                for row in ranked
            ],
        })
    return {
        "frame_count": total,
        "eligible_frames": eligible_frames,
        "frames_without_candidate": total - eligible_frames,
        "first_choice_shares": shares,
        "first_choice_gap": gap,
        "balance_alpha": projection.BALANCE_ALPHA,
        "choice_gap_limit": projection.CHOICE_GAP_LIMIT,
        "balanced_within_limit": gap <= projection.CHOICE_GAP_LIMIT,
        "frame_guardrail_hits": dict(frame_guards),
        "out_of_range_volume_readings": out_of_range,
        "review_seed": _seed(volume_key),
        "sample_readings": sample,
        "training_sha256": index["fingerprint"],
    }
