import math
import sys

from qdrant_client import QdrantClient, models

from brute_force import brute_force
from data import make_data
from load import COLLECTION, load


def search_qdrant(client, query, color, limit):
    result = client.query_points(
        collection_name=COLLECTION,
        query=query.tolist(),
        query_filter=models.Filter(
            must=[models.FieldCondition(key="color", match=models.MatchValue(value=color))]
        ),
        search_params=models.SearchParams(exact=True),
        limit=limit,
    )
    return [(point.id, point.score) for point in result.points]


def find_problems(actual, vectors, colors, query, color, limit):
    """Return a list of rule violations. An empty list means a match."""
    problems = []
    expected = brute_force(vectors, colors, query, color, limit)
    true_scores = dict(brute_force(vectors, colors, query, color, len(vectors)))
    ids = [i for i, _ in actual]

    if len(actual) != len(expected):
        problems.append(f"got {len(actual)} results, expected {len(expected)}")
    if len(set(ids)) < len(ids):
        problems.append("duplicate ids")
    for i, score in actual:
        if i not in true_scores:
            problems.append(f"id {i} does not match the filter")
        elif not close(score, true_scores[i]):
            problems.append(f"id {i} has score {score}, real score {true_scores[i]}")
    # compare scores by rank, so tied points may swap places
    for rank, (a, e) in enumerate(zip(actual, expected), start=1):
        if not close(a[1], e[1]):
            problems.append(f"rank {rank}: got {a}, expected {e}")
    return problems


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    color, limit = "red", 10
    vectors, colors, query = make_data(seed)
    client = QdrantClient(url="http://localhost:6333")
    load(client, vectors, colors)

    actual = search_qdrant(client, query, color, limit)
    expected = brute_force(vectors, colors, query, color, limit)
    print("rank  qdrant             brute force")
    for rank, (a, e) in enumerate(zip(actual, expected), start=1):
        print(f"{rank:>4}  {a[0]:>4} {a[1]:>10.5f}    {e[0]:>4} {e[1]:>10.5f}")

    problems = find_problems(actual, vectors, colors, query, color, limit)
    for problem in problems:
        print("PROBLEM:", problem)
    print(f"seed {seed}:", "MISMATCH" if problems else "MATCH")
    sys.exit(1 if problems else 0)
