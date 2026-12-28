import sys

import numpy as np

from batch import make_searches
from brute_force import brute_force
from cases import make_case
from compare import find_problems
from data import make_data
from databases import read_command, report

# The largest half-size float is 65,504 and the smallest is about 6e-8, so these don't fit.
TOO_BIG_OR_SMALL = ("huge", "tiny")
# Qdrant scales a vector to length 1 before rounding it and pgvector doesn't, so a cosine
# can be off by a rounding step (1/2048) for each of: this data, this query, Qdrant's two.
COSINE_SLACK = 4 / 2048


def make_half_case(seed):
    case = make_case(seed)
    return case._replace(shape="plain") if case.shape in TOO_BIG_OR_SMALL else case


def right_answer(vectors, fields, query, where, distance):
    """Round the numbers the way the database has to, then compare with every point."""
    vectors, query = vectors.astype(np.float16), query.astype(np.float16)
    answers = brute_force(vectors, fields, query, where, distance)
    if "cosine" in distance:
        return [answer._replace(slack=COSINE_SLACK) for answer in answers]
    return answers


def check_seed(db, seed, formula=None):
    """Store 16-bit floats instead of 32-bit ones, and check 30 exact searches."""
    case = make_half_case(seed)
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    db.load(vectors, fields, case.distance, storage="half")
    problems = []
    for query, where, limit, offset in make_searches(seed, case.shape, case.dim):
        truth = right_answer(vectors, fields, query, where, formula or case.distance)
        actual = db.search(query, where, limit, offset)
        for problem in find_problems(actual, truth, limit, offset):
            problems.append(f"{where}, limit {limit}, offset {offset}: {problem}")
    return problems


if __name__ == "__main__":
    count, db = read_command(20)
    failed = matched = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        matched += not problems
        failed += report(
            db, seed, make_half_case(seed), problems, lambda rule: check_seed(db, seed, rule)
        )
    print(f"{matched} of {count} seeds matched with half-size numbers, {failed} new mismatches")
    sys.exit(1 if failed else 0)
