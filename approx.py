import sys
import time

import numpy as np
from qdrant_client import QdrantClient, models

from brute_force import brute_force
from changes import apply_locally, apply_to_qdrant, make_changes
from compare import broken_rules, search_qdrant
from data import COLORS, make_data
from load import COLLECTION, create, insert

SEARCHES = 20


def load_indexed(client, vectors, colors):
    """Load the data with settings that force Qdrant to build its HNSW index."""
    create(
        client,
        vectors.shape[1],
        # low thresholds (in kB), since small collections are normally not indexed
        hnsw_config=models.HnswConfigDiff(m=8, ef_construct=32, full_scan_threshold=10),
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=1, default_segment_number=1
        ),
    )
    client.create_payload_index(
        COLLECTION, "color", field_schema=models.PayloadSchemaType.KEYWORD, wait=True
    )
    insert(client, vectors, colors)
    wait_for_index(client, len(vectors))


def wait_for_index(client, count, seconds=30):
    deadline = time.time() + seconds
    while time.time() < deadline:
        info = client.get_collection(COLLECTION)
        if info.status == "green" and info.indexed_vectors_count >= count:
            return
        time.sleep(0.1)
    raise RuntimeError("Qdrant did not finish its index in time")


def check_searches(client, rng, vectors, colors):
    """Run random approximate searches. Return problems, hits and possible hits."""
    problems, hits, possible = [], 0, 0
    for _ in range(SEARCHES):
        query = rng.normal(size=vectors.shape[1]).astype(np.float32)
        color = str(rng.choice(COLORS))
        limit = int(rng.choice([1, 10, 50]))
        ef = int(rng.choice([1, 16, 128]))  # higher ef searches more of the graph
        actual = search_qdrant(client, query, color, limit, exact=False, hnsw_ef=ef)
        everything = brute_force(vectors, colors, query, color, len(vectors))
        best = {i for i, _ in everything[:limit]}
        hits += len(best & {i for i, _ in actual})
        possible += len(best)
        for problem in broken_rules(actual, dict(everything), limit):
            problems.append(f"{color}, limit {limit}, ef {ef}: {problem}")
    return problems, hits, possible


def check_seed(client, seed):
    """Search a fresh index, then change 200 points and search again."""
    rng = np.random.default_rng([seed, 3])
    vectors, colors, _ = make_data(seed)
    load_indexed(client, vectors, colors)
    before = check_searches(client, rng, vectors, colors)
    for change in make_changes(seed, colors, dim=vectors.shape[1], count=200):
        apply_locally(change, vectors, colors)
        apply_to_qdrant(client, change)
    after = check_searches(client, rng, vectors, colors)
    return before[0] + after[0], before[1] + after[1], before[2] + after[2]


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    client = QdrantClient(url="http://localhost:6333")
    failed = total_hits = total_possible = 0
    for seed in range(count):
        problems, hits, possible = check_seed(client, seed)
        total_hits += hits
        total_possible += possible
        if problems:
            failed += 1
            print(f"seed {seed}: BROKEN RULE")
            for problem in problems:
                print("  ", problem)
    # missing some of the best results is allowed here, so recall is only information
    print(f"recall: {total_hits / total_possible:.1%}")
    print(f"{count - failed} of {count} seeds broke no rules")
    sys.exit(1 if failed else 0)
