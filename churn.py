import sys

import numpy as np

from brute_force import brute_force
from cases import make_case
from changes import apply_locally, make_changes
from compare import find_problems
from data import make_data
from databases import read_command, report

ROUNDS = 5


def same_vector(stored, sent, distance):
    if distance == "cosine":  # Qdrant keeps only the direction
        stored = stored / np.linalg.norm(stored.astype(float))
        sent = sent / np.linalg.norm(sent.astype(float))
        return np.allclose(stored, sent, rtol=0, atol=1e-5)
    return np.array_equal(stored, sent)


def check_points(db, vectors, fields, distance):
    """Compare every stored point with what should be there now."""
    problems = []
    stored = db.read_points(len(fields))
    for i, expected in enumerate(fields):
        if expected is None:
            if i in stored:
                problems.append(f"id {i} was deleted but is still stored")
        elif i not in stored:
            problems.append(f"id {i} is missing")
        elif stored[i][0] != expected:
            problems.append(f"id {i} has {stored[i][0]}, expected {expected}")
        elif not same_vector(stored[i][1], vectors[i], distance):
            problems.append(f"id {i} has the wrong vector")
    return problems


def check_round(db, step, vectors, fields, query, distance, formula):
    """Make one batch of changes, then search and compare."""
    for change in make_changes(step, vectors, fields):
        apply_locally(change, vectors, fields)
        db.apply(change)
    case = make_case(step)
    truth = brute_force(vectors, fields, query, case.where, formula or distance)
    actual = db.search(query, case.where, case.limit, case.offset)
    problems = find_problems(actual, truth, case.limit, case.offset)
    return problems + check_points(db, vectors, fields, distance)


def check_seed(db, seed, formula=None):
    case = make_case(seed)
    vectors, fields, query = make_data(seed, case.shape, dim=case.dim)
    db.load(vectors, fields, case.distance)
    problems = []
    for number in range(ROUNDS):
        step = seed * ROUNDS + number  # a different seed for every round
        for problem in check_round(db, step, vectors, fields, query, case.distance, formula):
            problems.append(f"round {number}: {problem}")
    return problems


if __name__ == "__main__":
    count, db = read_command(20)
    failed = matched = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        matched += not problems
        failed += report(
            db, seed, make_case(seed), problems, lambda rule: check_seed(db, seed, rule)
        )
    print(f"{matched} of {count} seeds matched after changes, {failed} new mismatches")
    sys.exit(1 if failed else 0)
