import sys

import numpy as np

from brute_force import BIT_DISTANCES, brute_force
from cases import FILTERS, LIMITS, OFFSETS, make_case, pick
from changes import apply_locally, make_changes
from compare import broken_rules, find_problems
from data import make_data
from databases import read_command, report

SEARCHES = 20
# Bits are stored 8 to a byte and compared 64 or 512 at a time, so stay close to those.
DIMS = [1, 7, 8, 9, 63, 64, 65, 130, 512, 1000]
# the share of bits that is 1
FILLED = [0.01, 0.1, 0.5, 0.99]


def make_bit_case(seed):
    rng = np.random.default_rng([seed, 12])
    return make_case(seed)._replace(
        shape=pick(rng, ["plain", "copies"]),
        distance=pick(rng, list(BIT_DISTANCES)),
        dim=pick(rng, DIMS),
    )


def random_bits(rng, count, dim, filled):
    """Some vectors are all zeros or all ones, more often when they are short."""
    return (rng.random((count, dim)) < filled).astype(np.float32)


def make_bit_data(seed, case):
    rng = np.random.default_rng([seed, 13])
    _, fields, _ = make_data(seed)
    vectors = random_bits(rng, len(fields), case.dim, pick(rng, FILLED))
    if case.shape == "copies":  # only 10 different vectors
        vectors = vectors[rng.integers(10, size=len(vectors))]
    return vectors, fields


def make_query(rng, vectors):
    """Half of the searches are for a stored vector with a few bits flipped."""
    count, dim = vectors.shape
    if rng.random() < 0.5:
        return random_bits(rng, 1, dim, pick(rng, FILLED))[0]
    return np.abs(vectors[rng.integers(count)] - random_bits(rng, 1, dim, 0.05)[0])


def check_searches(db, rng, vectors, fields, distance):
    problems = []
    for _ in range(SEARCHES):
        query = make_query(rng, vectors)
        where, limit, offset = pick(rng, FILTERS), pick(rng, LIMITS), pick(rng, OFFSETS)
        truth = brute_force(vectors, fields, query, where, distance)
        found = find_problems(db.search(query, where, limit, offset), truth, limit, offset)
        # through the index it may miss some of the best, but the rest still has to hold
        found += broken_rules(db.search(query, where, limit, exact=False), truth, limit)
        problems += [f"{where}, limit {limit}, offset {offset}: {problem}" for problem in found]
    return problems


def check_seed(db, seed):
    """Search vectors of bits, change 100 points and search again."""
    case = make_bit_case(seed)
    vectors, fields = make_bit_data(seed, case)
    rng = np.random.default_rng([seed, 14])
    db.load_indexed(vectors, fields, case.distance, "bits")
    problems = check_searches(db, rng, vectors, fields, case.distance)
    for change in make_changes(seed, vectors, fields, count=100):
        apply_locally(change, vectors, fields)
        db.apply(change)
    return problems + check_searches(db, rng, vectors, fields, case.distance)


if __name__ == "__main__":
    count, db = read_command(20)
    if "bits" not in db.storages:
        sys.exit("Qdrant can't store vectors of bits, so there is nothing to check")
    failed = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        failed += report(db, seed, make_bit_case(seed), problems, lambda rule: problems)
    print(f"{count - failed} of {count} seeds matched with bits, {failed} new mismatches")
    sys.exit(1 if failed else 0)
