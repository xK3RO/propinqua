import sys

import numpy as np

from brute_force import brute_force
from cases import FILTERS, LIMITS, OFFSETS, make_case, pick
from changes import apply_locally, make_changes
from compare import find_problems
from data import make_data, never_zero, reshape
from databases import read_command, report

SEARCHES = 20
# numbers per vector, and the share of them that isn't zero
DIMS = [30, 300, 3000]
FILLED = [0.003, 0.03, 0.3]


def make_sparse_case(db, seed):
    case = make_case(seed)
    rng = np.random.default_rng([seed, 8])
    shape = pick(rng, ["plain", "copies", "ties", "mixed"])
    return case._replace(shape=shape, distance=pick(rng, db.sparse_distances), dim=pick(rng, DIMS))


def empty_out(rng, rows):
    """Turn most of the numbers into zeros, more in some data than in other."""
    return never_zero(rows * (rng.random(rows.shape) < pick(rng, FILLED)))


def right_answer(db, vectors, fields, query, where, distance):
    if db.sparse_needs_overlap:
        # Qdrant leaves out points that have no filled place in common with the query
        shared = (vectors * query != 0).any(axis=1)
        fields = [point if found else None for point, found in zip(fields, shared)]
    return brute_force(vectors, fields, query, where, distance)


def check_searches(db, rng, vectors, fields, case):
    problems = []
    queries = reshape(rng, case.shape, rng.normal(size=(SEARCHES, case.dim)))
    for query in empty_out(rng, queries).astype(np.float32):
        where, limit, offset = pick(rng, FILTERS), pick(rng, LIMITS), pick(rng, OFFSETS)
        truth = right_answer(db, vectors, fields, query, where, case.distance)
        # neither database has an index here that may miss results, so both have to be right
        for exact in (True, False):
            actual = db.search(query, where, limit, offset, exact)
            for problem in find_problems(actual, truth, limit, offset):
                problems.append(f"{where}, limit {limit}, offset {offset}, exact={exact}: {problem}")
    return problems


def check_seed(db, seed):
    """Search vectors that are mostly zeros, change 100 points and search again."""
    case = make_sparse_case(db, seed)
    rng = np.random.default_rng([seed, 9])
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    vectors = empty_out(rng, vectors)
    db.load(vectors, fields, case.distance, storage="sparse")
    problems = check_searches(db, rng, vectors, fields, case)
    for change in make_changes(seed, vectors, fields, count=100):
        apply_locally(change, vectors, fields)
        db.apply(change)
    return problems + check_searches(db, rng, vectors, fields, case)


if __name__ == "__main__":
    count, db = read_command(20)
    failed = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        # the known cosine bug is about vectors stored in full, so it can't explain these
        failed += report(db, seed, make_sparse_case(db, seed), problems, lambda rule: problems)
    print(f"{count - failed} of {count} seeds matched with sparse vectors, {failed} new mismatches")
    sys.exit(1 if failed else 0)
