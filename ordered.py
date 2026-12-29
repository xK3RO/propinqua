import sys
from collections import defaultdict

from brute_force import matches
from cases import make_case
from changes import apply_locally, make_changes
from data import make_data
from databases import read_command, report
from pages import PAGE_SIZES

ORDERS = [("price", False), ("price", True), ("added", False), ("added", True)]


def read_in_order(db, where, field, descending, size):
    """Read (id, value) pairs one page at a time, sorted by a field.

    The next page starts at the last value, so it has to skip the ids with that
    value that were read already.
    """
    pairs = []
    while True:
        last = pairs[-1][1] if pairs else None
        seen = [i for i, value in pairs if value == last]
        page = db.read_sorted(where, field, descending, size, last, seen)
        if len(page) > size:
            raise RuntimeError(f"asked for {size} points and got {len(page)}")
        pairs += page
        if len(page) < size:
            return pairs


def expected_order(fields, where, field, descending):
    """Points that match and have the field. Ties can come in any order."""
    pairs = [
        (i, point[field])
        for i, point in enumerate(fields)
        if matches(point, where) and point[field] is not None
    ]
    return sorted(pairs, key=lambda pair: pair[1], reverse=descending)


def compare_orders(actual, expected):
    problems = []
    for rank, (got, wanted) in enumerate(zip(actual, expected), start=1):
        if got[1] != wanted[1]:
            problems.append(f"place {rank} has {got[1]}, expected {wanted[1]}")
            break
    if len(actual) != len(expected):
        problems.append(f"read {len(actual)} points, expected {len(expected)}")
    got, wanted = by_value(actual), by_value(expected)
    for value in wanted:
        if got[value] != wanted[value]:
            problems.append(f"ids with {value}: {got[value][:5]}, expected {wanted[value][:5]}")
    return problems


def by_value(pairs):
    groups = defaultdict(list)
    for i, value in sorted(pairs):
        groups[value].append(i)
    return groups


def check_orders(db, fields, where, size):
    problems = []
    for field, descending in ORDERS:
        actual = read_in_order(db, where, field, descending, size)
        found = compare_orders(actual, expected_order(fields, where, field, descending))
        name = f"by {field}, {'highest' if descending else 'lowest'} first: "
        problems += [name + problem for problem in found]
    return problems


def check_seed(db, seed):
    case = make_case(seed)
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    db.load(vectors, fields, case.distance)
    db.index_fields()
    # pages of 1 would need thousands of requests
    size = PAGE_SIZES[1:][seed % 3]
    problems = check_orders(db, fields, case.where, size)
    for change in make_changes(seed, vectors, fields):
        apply_locally(change, vectors, fields)
        db.apply(change)
    return problems + check_orders(db, fields, case.where, size)


if __name__ == "__main__":
    count, db = read_command(20)
    if not hasattr(db, "read_sorted"):
        sys.exit("in pgvector this is plain Postgres sorting, so there is nothing to check")
    failed = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        # no scores here, so no known scoring bug can explain a problem
        failed += report(db, seed, make_case(seed), problems, lambda rule: problems)
    print(f"{count - failed} of {count} seeds matched when read in order, {failed} new mismatches")
    sys.exit(1 if failed else 0)
