import sys

import numpy as np

from batch import make_searches
from brute_force import brute_force
from cases import make_case, pick
from compare import broken_rules, find_problems
from data import make_data
from databases import read_command, report

# where to put the limit on the score: after this many of the best results
RANKS = [0, 1, 5, 50, 300]


def pick_worst(rng, truth):
    """Pick the worst score that is still allowed, halfway between two neighbors.

    Scores that are too close to tell apart after rounding stay on the same side.
    """
    rank = pick(rng, RANKS)
    if rank == 0 or rank >= len(truth):
        # nothing is good enough, or everything is
        best, last = truth[0], truth[-1]
        space = 1 + abs(best.score) + abs(last.score)
        return best.score + space if rank == 0 else last.score - space
    while rank < len(truth):
        above, below = truth[rank - 1], truth[rank]
        if above.score - below.score > 4 * (above.slack + below.slack):
            return (above.score + below.score) / 2
        rank += 1
    return None  # no gap is big enough


def check_searches(db, seed, case, vectors, fields, formula):
    rng = np.random.default_rng([seed, 15])
    problems = []
    for query, where, limit, offset in make_searches(seed, case.shape, case.dim):
        truth = brute_force(vectors, fields, query, where, formula or case.distance)
        worst = pick_worst(rng, truth) if truth else None
        if worst is None:
            continue
        good = [answer for answer in truth if answer.score > worst]
        found = find_problems(db.search(query, where, limit, offset, worst=worst), good, limit, offset)
        # an approximate search may miss some of the best, but the rest still has to hold
        found += broken_rules(db.search(query, where, limit, exact=False, worst=worst), good, limit)
        problems += [f"{where}, limit {limit}, offset {offset}, worst {worst}: {problem}" for problem in found]
    return problems


def check_seed(db, seed, formula=None):
    """Ask only for results with a good enough score, without and with an index."""
    case = make_case(seed)
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    problems = []
    for load in (db.load, db.load_indexed):
        load(vectors, fields, case.distance)
        problems += check_searches(db, seed, case, vectors, fields, formula)
    return problems


if __name__ == "__main__":
    count, db = read_command(20)
    failed = matched = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        matched += not problems
        failed += report(db, seed, make_case(seed), problems, lambda rule: check_seed(db, seed, rule))
    print(f"{matched} of {count} seeds matched with a limit on the score, {failed} new mismatches")
    sys.exit(1 if failed else 0)
