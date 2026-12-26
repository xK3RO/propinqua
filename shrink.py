import sys
from typing import NamedTuple

import numpy as np

from brute_force import brute_force
from cases import make_case
from compare import find_problems
from data import make_data
from databases import read_command


class Search(NamedTuple):
    vectors: np.ndarray
    fields: list
    query: np.ndarray
    where: tuple | None
    limit: int
    offset: int
    distance: str


def problems_in(db, search):
    """Run one exact search on a fresh table and return what is wrong with it."""
    vectors, fields, query, where, limit, offset, distance = search
    db.load(vectors, fields, distance)
    truth = brute_force(vectors, fields, query, where, distance)
    return find_problems(db.search(query, where, limit, offset), truth, limit, offset)


def keep_rows(search, keep):
    fields = [point for point, kept in zip(search.fields, keep) if kept]
    return search._replace(vectors=search.vectors[keep], fields=fields)


def one_digit(numbers):
    """Round to one digit, so 0.6712 becomes 0.7."""
    rounded = [float(f"{number:.0e}") for number in numbers.ravel()]
    return np.array(rounded, dtype=np.float32).reshape(numbers.shape)


def smaller(search):
    """Yield simpler versions of a search, biggest cuts first."""
    count, dim = search.vectors.shape
    if search.offset:  # first, because skipped rows can't be cut
        yield search._replace(offset=0)
    size = count // 2
    while size:
        for start in range(0, count, size):
            keep = np.ones(count, dtype=bool)
            keep[start : start + size] = False
            if keep.any():
                yield keep_rows(search, keep)
        size //= 2
    if search.where is not None:
        yield search._replace(where=None)
    if search.limit > 1:
        yield search._replace(limit=1)
    for column in range(dim if dim > 1 else 0):
        yield search._replace(
            vectors=np.delete(search.vectors, column, axis=1),
            query=np.delete(search.query, column),
        )
    vectors, query = one_digit(search.vectors), one_digit(search.query)
    if (vectors != search.vectors).any() or (query != search.query).any():
        yield search._replace(vectors=vectors, query=query)


def usable(search):
    """An all-zero vector has no direction, so it would only confuse the result."""
    return search.query.any() and search.vectors.any(axis=1).all()


def shrink(db, search):
    """Keep taking the first simpler version that still goes wrong."""
    while True:
        for candidate in smaller(search):
            if usable(candidate) and problems_in(db, candidate):
                search = candidate
                break
        else:
            return search


if __name__ == "__main__":
    seed, db = read_command(0)
    case = make_case(seed)
    vectors, fields, query = make_data(seed, case.shape, dim=case.dim)
    search = Search(
        vectors, fields, query, case.where, case.limit, case.offset, case.distance
    )
    if not problems_in(db, search):
        sys.exit(f"seed {seed} has no problem to shrink")
    search = shrink(db, search)
    print(f"seed {seed}, from {len(vectors)} points down to {len(search.vectors)}")
    print("distance:", search.distance)
    print("filter:", search.where, "| limit:", search.limit, "| offset:", search.offset)
    print("query:", search.query.tolist())
    for i, (vector, point) in enumerate(zip(search.vectors, search.fields)):
        print(f"point {i}: {point} {vector.tolist()}")
    for problem in problems_in(db, search):
        print("PROBLEM:", problem)
