import sys

import numpy as np

from brute_force import BUGGY, DISTANCES, Answer, matches
from cases import FILTERS, LIMITS, OFFSETS, make_case, pick
from changes import apply_locally, make_changes
from compare import broken_rules, find_problems
from data import make_data, reshape
from databases import read_command, report

POINTS = 500
SEARCHES = 20
# a point and a search have from 1 to this many vectors
MOST = 5


def make_points(seed, case):
    """Give every point a few vectors of its own, as one array with a row for each."""
    rng = np.random.default_rng([seed, 10])
    rows, fields, _ = make_data(seed, case.shape, count=POINTS * MOST, dim=case.dim)
    sizes = rng.integers(1, MOST + 1, size=POINTS)
    points = [rows[i * MOST : i * MOST + size] for i, size in enumerate(sizes)]
    return points, fields[:POINTS]


def right_answer(points, fields, query, where, distance):
    """For each vector in the search, take a point's best score, then add those up."""
    starts = np.cumsum([0] + [len(point) for point in points[:-1]])
    rows = np.vstack(points).astype(float)
    best = [best_scores(rows, part, starts, distance) for part in query.astype(float)]
    totals, slacks = np.sum(best, axis=0)
    if distance == "euclid":
        # Qdrant adds up squared distances and takes one root at the end, see findings/0002
        totals = -np.sqrt(np.sum([scores**2 for scores, _ in best], axis=0))
    answers = [
        Answer(i, float(totals[i]), float(slacks[i]))
        for i in range(len(points))
        if matches(fields[i], where)
    ]
    return sorted(answers, key=lambda answer: -answer.score)


def best_scores(rows, part, starts, distance):
    """Each point's best score for one vector, and how far off it can be."""
    scores, slacks = (DISTANCES | BUGGY)[distance](rows, part)
    return np.maximum.reduceat(scores, starts), np.maximum.reduceat(slacks, starts)


def check_searches(db, rng, points, fields, case, formula):
    problems = []
    for _ in range(SEARCHES):
        rows = reshape(rng, case.shape, rng.normal(size=(10, case.dim))).astype(np.float32)
        query = rows[: rng.integers(1, MOST + 1)]
        where, limit, offset = pick(rng, FILTERS), pick(rng, LIMITS), pick(rng, OFFSETS)
        truth = right_answer(points, fields, query, where, formula or case.distance)
        found = find_problems(db.search(query, where, limit, offset), truth, limit, offset)
        # an approximate search may miss some of the best, but the rest still has to hold
        found += broken_rules(db.search(query, where, limit, exact=False), truth, limit)
        for problem in found:
            problems.append(f"{len(query)} vectors, {where}, limit {limit}, offset {offset}: {problem}")
    return problems


def check_seed(db, seed, formula=None):
    """Search points that have several vectors each, without and with an index."""
    return [
        problem
        for load in (db.load, db.load_indexed)
        for problem in check_loaded(db, seed, load, formula)
    ]


def check_loaded(db, seed, load, formula):
    """Load the points, search them, change 100 of them and search again."""
    case = make_case(seed)
    rng = np.random.default_rng([seed, 11])
    points, fields = make_points(seed, case)
    load(points, fields, case.distance, "multi")
    problems = check_searches(db, rng, points, fields, case, formula)
    for change in make_multi_changes(seed, points, fields):
        apply_locally(change, points, fields)
        db.apply(change)
    return problems + check_searches(db, rng, points, fields, case, formula)


def make_multi_changes(seed, points, fields):
    """Plan changes as usual, and turn each new vector into one point's vectors, mixed up."""
    rng = np.random.default_rng([seed, 12])
    places = np.arange(len(points))[:, None]
    for kind, point_id, new, _ in make_changes(seed, places, fields, count=100):
        vectors = rng.permutation(pick(rng, points), axis=1) if kind == "replace" else None
        yield kind, point_id, new, vectors


if __name__ == "__main__":
    count, db = read_command(20)
    if "multi" not in db.storages:
        sys.exit("pgvector has no such search, so there is nothing to check")
    failed = matched = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        matched += not problems
        failed += report(db, seed, make_case(seed), problems, lambda rule: check_seed(db, seed, rule))
    print(f"{matched} of {count} seeds matched with several vectors per point, {failed} new mismatches")
    sys.exit(1 if failed else 0)
