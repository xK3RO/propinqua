import sys

import numpy as np

from brute_force import brute_force
from cases import FILTERS, make_case, pick
from changes import apply_locally, make_changes
from compare import broken_rules, find_problems
from data import make_data, reshape
from databases import read_command, report
from half import make_half_case, right_answer

SEARCHES = 20


def count_hits(actual, best):
    """Count results as good as the worst of the best ones, so ties count too."""
    if not best:
        return 0
    worst = best[-1]
    return sum(score >= worst.score - 2 * worst.slack for _, score in actual)


def check_searches(db, rng, vectors, fields, case, formula, answer=brute_force):
    """Run random approximate searches. Return problems, hits and possible hits."""
    problems, hits, possible = [], 0, 0
    queries = reshape(rng, case.shape, rng.normal(size=(SEARCHES, vectors.shape[1])))
    for query in queries.astype(np.float32):
        where, limit = pick(rng, FILTERS), pick(rng, [1, 10, 50])
        ef = pick(rng, [1, 16, 128])  # higher ef searches more of the graph
        truth = answer(vectors, fields, query, where, formula or case.distance)
        actual = db.search(query, where, limit, exact=False, ef=ef)
        hits += count_hits(actual, truth[:limit])
        possible += len(truth[:limit])
        for problem in broken_rules(actual, truth, limit):
            problems.append(f"{where}, limit {limit}, ef {ef}: {problem}")
        # exact search has to be right on an indexed or compressed collection too
        for problem in find_problems(db.search(query, where, limit), truth, limit):
            problems.append(f"{where}, limit {limit}, exact: {problem}")
    return problems, hits, possible


def make_approx_case(seed, compression):
    return make_half_case(seed) if compression == "half" else make_case(seed)


def check_seed(db, seed, compression="none", formula=None):
    """Search a fresh index, then change 200 points and search again."""
    rng = np.random.default_rng([seed, 3])
    case = make_approx_case(seed, compression)
    # half-size numbers are all the database keeps, so the right answer uses them too
    answer = right_answer if compression == "half" else brute_force
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    db.load_indexed(vectors, fields, case.distance, compression)
    before = check_searches(db, rng, vectors, fields, case, formula, answer)
    for change in make_changes(seed, vectors, fields, count=200):
        apply_locally(change, vectors, fields)
        db.apply(change)
    after = check_searches(db, rng, vectors, fields, case, formula, answer)
    return before[0] + after[0], before[1] + after[1], before[2] + after[2]


def check_compression(db, compression, count):
    """Check many seeds with one kind of compression. Return the number of new problems."""
    failed = passed = total_hits = total_possible = 0
    for seed in range(count):
        problems, hits, possible = check_seed(db, seed, compression)
        total_hits += hits
        total_possible += possible
        passed += not problems
        failed += report(
            db,
            seed,
            make_approx_case(seed, compression),
            problems,
            lambda rule: check_seed(db, seed, compression, rule)[0],
        )
    # missing some of the best results is allowed here, so recall is only information
    recall = f"recall {total_hits / total_possible:.1%}"
    print(f"{compression}: {passed} of {count} seeds passed, {failed} new problems, {recall}")
    return failed


if __name__ == "__main__":
    count, db = read_command(10)
    failed = [check_compression(db, name, count) for name in db.compressions]
    sys.exit(1 if any(failed) else 0)
