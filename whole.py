import sys

import numpy as np

from batch import make_searches
from brute_force import brute_force
from cases import make_case
from compare import broken_rules, find_problems
from data import make_data, never_zero
from databases import read_command, report

BIGGEST = 255


def as_bytes(rows, shape, scale):
    """Turn numbers into whole ones from 0 to 255, which fit in one byte each."""
    rows = np.minimum(np.abs(rows) / scale, 1) * BIGGEST
    if shape == "huge":  # all close to 255, where sums get as big as they can
        rows = BIGGEST - rows // 10
    return never_zero(np.atleast_2d(np.rint(rows))).astype(np.float32)


def check_seed(db, seed, formula=None):
    """Store each number as one byte, and check 30 searches without and with an index."""
    case = make_case(seed)
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    scale = np.abs(vectors).max()
    vectors = as_bytes(vectors, case.shape, scale)
    db.load(vectors, fields, case.distance, storage="bytes")
    problems = check_searches(db, seed, case, vectors, fields, scale, formula)
    db.load_indexed(vectors, fields, case.distance, "bytes")
    return problems + check_searches(db, seed, case, vectors, fields, scale, formula)


def check_searches(db, seed, case, vectors, fields, scale, formula):
    problems = []
    for query, where, limit, offset in make_searches(seed, case.shape, case.dim):
        query = as_bytes(query, case.shape, scale)[0]
        truth = brute_force(vectors, fields, query, where, formula or case.distance)
        found = find_problems(db.search(query, where, limit, offset), truth, limit, offset)
        # an approximate search may miss some of the best, but the rest still has to hold
        found += broken_rules(db.search(query, where, limit, exact=False), truth, limit)
        for problem in found:
            problems.append(f"{where}, limit {limit}, offset {offset}: {problem}")
    return problems


if __name__ == "__main__":
    count, db = read_command(20)
    if "bytes" not in db.storages:
        sys.exit("pgvector can't store vectors as bytes, so there is nothing to check")
    failed = matched = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        matched += not problems
        failed += report(
            db, seed, make_case(seed), problems, lambda rule: check_seed(db, seed, rule)
        )
    print(f"{matched} of {count} seeds matched with whole numbers, {failed} new mismatches")
    sys.exit(1 if failed else 0)
