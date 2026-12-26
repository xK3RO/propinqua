import sys

import numpy as np

from brute_force import brute_force
from cases import FILTERS, LIMITS, OFFSETS, make_case, pick
from compare import find_problems
from data import make_data, reshape
from databases import read_command, report

SEARCHES = 30


def make_searches(seed, shape, dim):
    """Plan many different searches. Same seed, same searches."""
    rng = np.random.default_rng([seed, 5])
    queries = reshape(rng, shape, rng.normal(size=(SEARCHES, dim))).astype(np.float32)
    return [(query, pick(rng, FILTERS), pick(rng, LIMITS), pick(rng, OFFSETS)) for query in queries]


def check_seed(db, seed, formula=None):
    """Send all the searches at once, and check that each gets its own right answer."""
    case = make_case(seed)
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    db.load(vectors, fields, case.distance)
    searches = make_searches(seed, case.shape, case.dim)
    answers = db.search_batch(searches)
    if len(answers) != len(searches):
        return [f"got {len(answers)} answers for {len(searches)} searches"]
    problems = []
    for number, ((query, where, limit, offset), actual) in enumerate(zip(searches, answers)):
        truth = brute_force(vectors, fields, query, where, formula or case.distance)
        for problem in find_problems(actual, truth, limit, offset):
            problems.append(f"search {number}, {where}, limit {limit}, offset {offset}: {problem}")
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
    print(f"{matched} of {count} seeds matched in batches, {failed} new mismatches")
    sys.exit(1 if failed else 0)
