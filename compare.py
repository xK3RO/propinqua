import sys

from brute_force import brute_force
from cases import make_case
from data import make_data
from databases import known_bug, read_command


def broken_rules(actual, truth, limit):
    """Check the rules that hold for any search, exact or approximate."""
    problems = []
    real = {answer.id: answer for answer in truth}
    ids = [i for i, _ in actual]
    if len(actual) > limit:
        problems.append(f"got {len(actual)} results, limit was {limit}")
    if len(set(ids)) < len(ids):
        problems.append("duplicate ids")
    for i, score in actual:
        if i not in real:
            problems.append(f"id {i} does not match the filter")
        # written so that a score of nan counts as wrong
        elif not abs(score - real[i].score) <= real[i].slack:
            problems.append(f"id {i} has score {score}, real score {real[i].score}")
    for rank in range(1, len(actual)):
        (above_id, above), (_, below) = actual[rank - 1], actual[rank]
        slack = real[above_id].slack if above_id in real else 0
        if below > above + 2 * slack:
            problems.append(f"rank {rank + 1} scores higher than rank {rank}")
    return problems


def find_problems(actual, truth, limit):
    """Check an exact search. An empty list means a match."""
    real = {answer.id: answer for answer in truth}
    problems = broken_rules(actual, truth, limit)
    expected = truth[:limit]
    if len(actual) != len(expected):
        problems.append(f"got {len(actual)} results, expected {len(expected)}")
    # compare scores by rank, so tied points may swap places
    for rank, ((i, _), answer) in enumerate(zip(actual, expected), start=1):
        if i in real and abs(real[i].score - answer.score) > real[i].slack + answer.slack:
            problems.append(f"rank {rank}: got id {i}, expected id {answer.id}")
    return problems


def check_seed(db, seed):
    """Build the data for one seed, search it, and return any problems."""
    case = make_case(seed)
    vectors, colors, query = make_data(seed, case.shape)
    db.load(vectors, colors, case.distance)
    truth = brute_force(vectors, colors, query, case.where, case.distance)
    actual = db.search(query, case.where, case.limit)
    return actual, truth, find_problems(actual, truth, case.limit)


if __name__ == "__main__":
    seed, db = read_command(0)
    actual, truth, problems = check_seed(db, seed)
    print(make_case(seed))
    print("rank  database              brute force")
    for rank, ((i, score), answer) in enumerate(zip(actual[:10], truth), start=1):
        print(f"{rank:>4}  {i:>4} {score:>13.6g}    {answer.id:>4} {answer.score:>13.6g}")
    for problem in problems:
        print("PROBLEM:", problem)
    print(f"seed {seed}:", "MISMATCH" if problems else "MATCH", known_bug(db, make_case(seed)))
    sys.exit(1 if problems else 0)
