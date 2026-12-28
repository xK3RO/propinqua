import sys

from brute_force import matches
from cases import make_case
from changes import apply_locally, make_changes
from data import make_data
from databases import read_command, report

PAGE_SIZES = [1, 7, 100, 1000]


def read_pages(db, where, size, between_pages=lambda: None):
    """Read the ids of every matching point, one page at a time."""
    ids, after = [], None
    while True:
        page = db.read_page(where, size, after)
        if len(page) > size:
            raise RuntimeError(f"asked for {size} points and got {len(page)}")
        ids += page
        if len(page) < size:
            return ids
        after = page[-1]
        between_pages()


def check_quiet(db, fields, where, size):
    """Nothing changes, so the pages have to hold every matching id once, in order."""
    expected = [i for i, point in enumerate(fields) if matches(point, where)]
    actual = read_pages(db, where, size)
    problems = [] if actual == expected else [compare_ids(actual, expected)]
    count = db.count(where)
    if count != len(expected):
        problems.append(f"counted {count} points, expected {len(expected)}")
    return problems


def compare_ids(actual, expected):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    return f"missing ids {missing[:5]}, extra ids {extra[:5]}, {len(actual)} of {len(expected)} read"


def check_busy(db, seed, vectors, fields, where, size):
    """Points change between pages. The ones left alone still have to appear once."""
    before = list(fields)
    waiting = make_changes(seed, vectors, fields)
    touched = {change[1] for change in waiting}

    def change_one():
        if waiting:
            change = waiting.pop(0)
            apply_locally(change, vectors, fields)
            db.apply(change)

    actual = read_pages(db, where, size, change_one)
    problems = [] if len(set(actual)) == len(actual) else ["an id was read twice"]
    steady = [i for i in actual if i not in touched]
    expected = [i for i, point in enumerate(before) if matches(point, where) and i not in touched]
    if steady != expected:
        problems.append("while changing: " + compare_ids(steady, expected))
    return problems


def check_seed(db, seed):
    case = make_case(seed)
    vectors, fields, _ = make_data(seed, case.shape, dim=case.dim)
    db.load(vectors, fields, case.distance)
    size = PAGE_SIZES[seed % len(PAGE_SIZES)]
    problems = check_quiet(db, fields, case.where, size)
    problems += check_busy(db, seed, vectors, fields, case.where, size)
    # and once more, now that points were deleted, edited and replaced
    return problems + check_quiet(db, fields, case.where, size)


if __name__ == "__main__":
    count, db = read_command(20)
    failed = 0
    for seed in range(count):
        problems = check_seed(db, seed)
        # no scores here, so no known scoring bug can explain a problem
        failed += report(db, seed, make_case(seed), problems, lambda rule: problems)
    print(f"{count - failed} of {count} seeds matched when read in pages, {failed} new mismatches")
    sys.exit(1 if failed else 0)
