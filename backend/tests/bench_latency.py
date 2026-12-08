"""Benchmark candidate-sheet latency: 95th percentile must stay at or below 1.2s."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from domain import projection, review

P95_LIMIT = 1.2
QUEUE_FRAMES = 300


def large_index(rng):
    # a busy accession: several volumes, more than the 4/16 split of the brief
    proofs = []
    specs = [("VOL-A", 16, (55, 50, 40, 45)), ("VOL-B", 4, (35, 45, 60, 55)),
             ("VOL-C", 12, (60, 35, 30, 50)), ("VOL-D", 8, (40, 60, 55, 35))]
    for volume, count, center in specs:
        for i in range(count):
            proofs.append({
                "proof": f"{volume}-P{i:02}", "volume": volume,
                **{name: float(np.clip(center[j] + rng.normal(0, 3), 0, 100))
                   for j, name in enumerate(review.DESCRIPTORS)},
            })
    return proofs


def main():
    rng = np.random.default_rng(21)
    proofs = large_index(rng)
    index = projection.fit_index(proofs)
    queries, _ = review.review_frames(proofs, "VOL-A|VOL-B|VOL-C|VOL-D")

    # cold fit + one evaluation, as a real worker job pays it
    start = time.perf_counter()
    projection.neighbors(queries[0], proofs)
    cold = time.perf_counter() - start

    # warm path: 300 frames queued behind one another, timed individually
    latencies = []
    for query in queries:
        start = time.perf_counter()
        projection.evaluate(index, query)
        latencies.append(time.perf_counter() - start)
    latencies.sort()
    p95 = latencies[int(0.95 * len(latencies)) - 1]
    total = sum(latencies)

    # batch path actually used by the 300-frame review
    start = time.perf_counter()
    projection.evaluate_batch(index, queries)
    batch = time.perf_counter() - start

    print(f"frames queued          : {QUEUE_FRAMES}")
    print(f"cold job (fit+rank)    : {cold * 1000:.2f} ms")
    print(f"warm p50               : {latencies[len(latencies) // 2] * 1000:.2f} ms")
    print(f"warm p95               : {p95 * 1000:.2f} ms  (limit {P95_LIMIT * 1000:.0f} ms)")
    print(f"warm max               : {latencies[-1] * 1000:.2f} ms")
    print(f"300-frame batch total  : {batch * 1000:.2f} ms ({batch / QUEUE_FRAMES * 1000:.2f} ms/frame)")
    print(f"sum of warm evaluations: {total * 1000:.2f} ms")
    assert p95 <= P95_LIMIT, f"p95 {p95:.3f}s exceeds {P95_LIMIT}s"
    assert cold <= P95_LIMIT, f"cold job {cold:.3f}s exceeds {P95_LIMIT}s"
    print("LATENCY OK")


if __name__ == "__main__":
    main()
