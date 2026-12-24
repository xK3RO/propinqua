import sys

from cases import make_case
from compare import find_problems
from data import make_data
from databases import read_command


def check_seed(db, seed):
    """Build the data for one seed, search it, and return any problems."""
    color, limit = make_case(seed)
    vectors, colors, query = make_data(seed)
    db.load(vectors, colors)
    actual = db.search(query, color, limit)
    return find_problems(actual, vectors, colors, query, color, limit)


if __name__ == "__main__":
    count, db = read_command(100)
    failed = []
    for seed in range(count):
        problems = check_seed(db, seed)
        if problems:
            failed.append(seed)
            color, limit = make_case(seed)
            print(f"seed {seed} ({color}, limit {limit}): MISMATCH")
            for problem in problems:
                print("  ", problem)
    print(f"{count - len(failed)} of {count} seeds matched")
    sys.exit(1 if failed else 0)
