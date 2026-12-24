import sys

import numpy as np

from brute_force import brute_force
from cases import SEARCH_COLORS
from changes import apply_locally, make_changes
from compare import broken_rules, find_problems
from data import make_data
from databases import read_command

SEARCHES = 20


def check_searches(db, rng, vectors, colors):
    """Run random approximate searches. Return problems, hits and possible hits."""
    problems, hits, possible = [], 0, 0
    for _ in range(SEARCHES):
        query = rng.normal(size=vectors.shape[1]).astype(np.float32)
        color = SEARCH_COLORS[rng.integers(len(SEARCH_COLORS))]
        limit = int(rng.choice([1, 10, 50]))
        ef = int(rng.choice([1, 16, 128]))  # higher ef searches more of the graph
        actual = db.search(query, color, limit, exact=False, ef=ef)
        everything = brute_force(vectors, colors, query, color, len(vectors))
        best = {i for i, _ in everything[:limit]}
        hits += len(best & {i for i, _ in actual})
        possible += len(best)
        for problem in broken_rules(actual, dict(everything), limit):
            problems.append(f"{color}, limit {limit}, ef {ef}: {problem}")
        # exact search has to be right on an indexed or compressed collection too
        actual = db.search(query, color, limit)
        for problem in find_problems(actual, vectors, colors, query, color, limit):
            problems.append(f"{color}, limit {limit}, exact: {problem}")
    return problems, hits, possible


def check_seed(db, seed, compression="none"):
    """Search a fresh index, then change 200 points and search again."""
    rng = np.random.default_rng([seed, 3])
    vectors, colors, _ = make_data(seed)
    db.load_indexed(vectors, colors, compression)
    before = check_searches(db, rng, vectors, colors)
    for change in make_changes(seed, colors, dim=vectors.shape[1], count=200):
        apply_locally(change, vectors, colors)
        db.apply(change)
    after = check_searches(db, rng, vectors, colors)
    return before[0] + after[0], before[1] + after[1], before[2] + after[2]


def check_compression(db, compression, count):
    """Check many seeds with one kind of compression. Return how many failed."""
    failed = total_hits = total_possible = 0
    for seed in range(count):
        problems, hits, possible = check_seed(db, seed, compression)
        total_hits += hits
        total_possible += possible
        if problems:
            failed += 1
            print(f"{compression}, seed {seed}: BROKEN RULE")
            for problem in problems:
                print("  ", problem)
    # missing some of the best results is allowed here, so recall is only information
    recall = f"recall {total_hits / total_possible:.1%}"
    print(f"{compression}: {count - failed} of {count} seeds broke no rules, {recall}")
    return failed


if __name__ == "__main__":
    count, db = read_command(5)
    failed = [check_compression(db, name, count) for name in db.compressions]
    sys.exit(1 if any(failed) else 0)
