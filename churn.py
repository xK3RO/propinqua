import sys

import numpy as np

from cases import make_case
from changes import apply_locally, make_changes
from compare import find_problems
from data import make_data
from databases import read_command

ROUNDS = 5


def check_points(db, vectors, colors):
    """Compare every stored point with what should be there now."""
    problems = []
    stored = db.read_points(len(colors))
    for i, color in enumerate(colors):
        if color is None:
            if i in stored:
                problems.append(f"id {i} was deleted but is still stored")
        elif i not in stored:
            problems.append(f"id {i} is missing")
        elif stored[i][0] != color:
            problems.append(f"id {i} has color {stored[i][0]}, expected {color}")
        elif not np.array_equal(stored[i][1], vectors[i]):
            problems.append(f"id {i} has the wrong vector")
    return problems


def check_round(db, step, vectors, colors, query):
    """Make one batch of changes, then search and compare."""
    for change in make_changes(step, colors, dim=vectors.shape[1]):
        apply_locally(change, vectors, colors)
        db.apply(change)
    color, limit = make_case(step)
    actual = db.search(query, color, limit)
    problems = find_problems(actual, vectors, colors, query, color, limit)
    return problems + check_points(db, vectors, colors)


def check_seed(db, seed):
    vectors, colors, query = make_data(seed)
    db.load(vectors, colors)
    problems = []
    for number in range(ROUNDS):
        step = seed * ROUNDS + number  # a different seed for every round
        for problem in check_round(db, step, vectors, colors, query):
            problems.append(f"round {number}: {problem}")
    return problems


if __name__ == "__main__":
    count, db = read_command(20)
    failed = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        if problems:
            failed += 1
            print(f"seed {seed}: MISMATCH")
            for problem in problems:
                print("  ", problem)
    print(f"{count - failed} of {count} seeds matched after deletes and updates")
    sys.exit(1 if failed else 0)
