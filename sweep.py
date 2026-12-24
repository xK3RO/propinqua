import sys

from qdrant_client import QdrantClient

from cases import make_case
from compare import find_problems, search_qdrant
from data import make_data
from load import load


def check_seed(client, seed):
    """Build the data for one seed, search it, and return any problems."""
    color, limit = make_case(seed)
    vectors, colors, query = make_data(seed)
    load(client, vectors, colors)
    actual = search_qdrant(client, query, color, limit)
    return find_problems(actual, vectors, colors, query, color, limit)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    client = QdrantClient(url="http://localhost:6333")
    failed = []
    for seed in range(count):
        problems = check_seed(client, seed)
        if problems:
            failed.append(seed)
            color, limit = make_case(seed)
            print(f"seed {seed} ({color}, limit {limit}): MISMATCH")
            for problem in problems:
                print("  ", problem)
    print(f"{count - len(failed)} of {count} seeds matched")
    sys.exit(1 if failed else 0)
