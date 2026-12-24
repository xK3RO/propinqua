import sys

import numpy as np
from qdrant_client import QdrantClient

from cases import make_case
from changes import apply_locally, apply_to_qdrant, make_changes
from compare import find_problems, search_qdrant
from data import make_data
from load import COLLECTION, load

ROUNDS = 5


def check_points(client, vectors, colors):
    """Compare every stored point with what should be there now."""
    problems = []
    stored = client.retrieve(
        COLLECTION, ids=list(range(len(colors))), with_payload=True, with_vectors=True
    )
    found = {point.id: point for point in stored}
    for i, color in enumerate(colors):
        if color is None:
            if i in found:
                problems.append(f"id {i} was deleted but is still stored")
        elif i not in found:
            problems.append(f"id {i} is missing")
        elif found[i].payload != {"color": color}:
            problems.append(f"id {i} has {found[i].payload}, expected color {color}")
        elif not np.array_equal(np.array(found[i].vector, dtype=np.float32), vectors[i]):
            problems.append(f"id {i} has the wrong vector")
    return problems


def check_round(client, step, vectors, colors, query):
    """Make one batch of changes, then search and compare."""
    for change in make_changes(step, colors, dim=vectors.shape[1]):
        apply_locally(change, vectors, colors)
        apply_to_qdrant(client, change)
    color, limit = make_case(step)
    actual = search_qdrant(client, query, color, limit)
    problems = find_problems(actual, vectors, colors, query, color, limit)
    return problems + check_points(client, vectors, colors)


def check_seed(client, seed):
    vectors, colors, query = make_data(seed)
    load(client, vectors, colors)
    problems = []
    for number in range(ROUNDS):
        step = seed * ROUNDS + number  # a different seed for every round
        for problem in check_round(client, step, vectors, colors, query):
            problems.append(f"round {number}: {problem}")
    return problems


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    client = QdrantClient(url="http://localhost:6333")
    failed = 0
    for seed in range(count):
        problems = check_seed(client, seed)
        if problems:
            failed += 1
            print(f"seed {seed}: MISMATCH")
            for problem in problems:
                print("  ", problem)
    print(f"{count - failed} of {count} seeds matched after deletes and updates")
    sys.exit(1 if failed else 0)
