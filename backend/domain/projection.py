"""Fit two principal axes on known proofs and rank prior-balanced album candidates.

Raw nearest-neighbour distance is biased toward albums that contribute more contact
proofs (a 16-print volume always wins against a 4-print volume of the same visual
proximity).  The evidence therefore keeps both the raw distance and a prior-balanced
distance ``distance * (proof_count / total_proofs) ** BALANCE_ALPHA`` so the curator
can read either ordering and see the balance factor that moved it.
"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core.errors import DomainError
from domain.negatives import traits

RESIDUAL_LIMIT = 0.9
DISTANCE_LIMIT = 1.8
MIN_PROOFS_PER_VOLUME = 3
BALANCE_ALPHA = 0.5
REVIEW_FRAMES = 300
CHOICE_GAP_LIMIT = 0.15


def fit_index(proofs):
    """Standardise the known proofs and fit the two-component projection space."""
    by_volume = Counter(row["volume"] for row in proofs)
    if len(proofs) < 8 or len(by_volume) < 2 or min(by_volume.values()) < 3:
        raise DomainError(409, "At least eight known proofs from two same-accession albums are required")
    sample = np.asarray([traits(row) for row in proofs], dtype=np.float64)
    if np.count_nonzero(np.std(sample, axis=0) > 1e-8) < 2:
        raise DomainError(409, "Contact proof index lacks feature variation")
    scaler = StandardScaler().fit(sample)
    normalized = scaler.transform(sample)
    if np.linalg.matrix_rank(normalized) < 2:
        raise DomainError(409, "Contact proof descriptors have fewer than two independent axes")
    pca = PCA(n_components=2, svd_solver="full").fit(normalized)
    projected = pca.transform(normalized)
    fingerprint = sha256(
        json.dumps([[p["proof"], p["volume"], traits(p)] for p in proofs]).encode()
    ).hexdigest()
    return {
        "proofs": proofs,
        "counts": by_volume,
        "scaler": scaler,
        "pca": pca,
        "projected": projected,
        "fingerprint": fingerprint,
    }


def _residual(index, point):
    reduced = index["pca"].transform(point)
    return float(np.linalg.norm(point - index["pca"].inverse_transform(reduced))), reduced


def _balanced(distance, count, total):
    return distance * (count / total) ** BALANCE_ALPHA


def _rank_rows(index, distances, residuals):
    """Apply eligibility, guardrails and prior balancing to one frame's distances."""
    proofs, counts, total = index["proofs"], index["counts"], len(index["proofs"])
    nearest = {}
    for ref, distance in zip(proofs, distances, strict=True):
        candidate = (float(distance), ref["proof"])
        if ref["volume"] not in nearest or candidate < nearest[ref["volume"]]:
            nearest[ref["volume"]] = candidate
    rows = []
    for volume, (distance, proof) in nearest.items():
        within_limits = distance <= DISTANCE_LIMIT and residuals <= RESIDUAL_LIMIT
        reason = None
        if counts[volume] < MIN_PROOFS_PER_VOLUME:
            reason = "too_few_proofs"
        elif not within_limits:
            reason = "outside_limits"
        rows.append({
            "volume": volume,
            "nearest_proof": proof,
            "proof_count": counts[volume],
            "distance": round(distance, 5),
            "balanced_distance": round(_balanced(distance, counts[volume], total), 5),
            "balance_factor": round((counts[volume] / total) ** BALANCE_ALPHA, 5),
            "eligible": reason is None,
            "ineligible_reason": reason,
        })
    # A numerically identical reading between eligible volumes cannot be read as a
    # preference, so every tied volume is withheld rather than promoted by ordering.
    eligible_distances = [row["distance"] for row in rows if row["eligible"]]
    tied = {value for value in eligible_distances if eligible_distances.count(value) > 1}
    guarded = []
    for row in rows:
        if row["eligible"] and row["distance"] in tied:
            row["eligible"] = False
            row["ineligible_reason"] = "tied_reading"
        if row["ineligible_reason"] is not None:
            guarded.append({"volume": row["volume"], "reason": row["ineligible_reason"]})
    rows.sort(key=lambda row: (row["balanced_distance"], row["distance"], row["volume"]))
    return rows, guarded


def evaluate(index, query):
    """Rank every same-accession volume for one negative frame."""
    point = index["scaler"].transform([traits(query)])
    residual, reduced = _residual(index, point)
    distances = np.linalg.norm(index["projected"] - reduced, axis=1)
    ranked, guarded = _rank_rows(index, distances, residual)
    return {
        "ranked": ranked,
        "guarded_volumes": guarded,
        "reconstruction_residual": round(residual, 5),
        "axis_variance_ratio": [round(float(ratio), 5) for ratio in index["pca"].explained_variance_ratio_],
        "training_sha256": index["fingerprint"],
        "balance_alpha": BALANCE_ALPHA,
    }


def neighbors(query, proofs):
    """Backward-compatible single-frame comparison used by the match sheet worker."""
    return evaluate(fit_index(proofs), query)


def evaluate_batch(index, queries):
    """Vectorised ranking for the 300-frame review queue; one PCA fit for all frames."""
    points = index["scaler"].transform(np.asarray([traits(q) for q in queries], dtype=np.float64))
    reduced = index["pca"].transform(points)
    residuals = np.linalg.norm(points - index["pca"].inverse_transform(reduced), axis=1)
    results = []
    for point, residual in zip(reduced, residuals, strict=True):
        distances = np.linalg.norm(index["projected"] - point, axis=1)
        ranked, _guarded = _rank_rows(index, distances, float(residual))
        results.append(ranked)
    return results
