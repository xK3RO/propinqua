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
    colors: list
    query: np.ndarray
    where: tuple | None
    limit: int
    distance: str


def problems_in(db, search):
    """Run one exact search on a fresh table and return what is wrong with it."""
    vectors, colors, query, where, limit, distance = search
    db.load(vectors, colors, distance)
    truth = brute_force(vectors, colors, query, where, distance)
    return find_problems(db.search(query, where, limit), truth, limit)


def keep_rows(search, keep):
    colors = [color for color, kept in zip(search.colors, keep) if kept]
    return search._replace(vectors=search.vectors[keep], colors=colors)


def one_digit(numbers):
    """Round to one digit, so 0.6712 becomes 0.7."""
    rounded = [float(f"{number:.0e}") for number in numbers.ravel()]
    return np.array(rounded, dtype=np.float32).reshape(numbers.shape)


def smaller(search):
    """Yield simpler versions of a search, biggest cuts first."""
    count, dim = search.vectors.shape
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
    vectors, colors, query = make_data(seed, case.shape)
    search = Search(vectors, colors, query, case.where, case.limit, case.distance)
    if not problems_in(db, search):
        sys.exit(f"seed {seed} has no problem to shrink")
    search = shrink(db, search)
    print(f"seed {seed}, from {len(vectors)} points down to {len(search.vectors)}")
    print("distance:", search.distance)
    print("filter:", search.where, "| limit:", search.limit)
    print("query:", search.query.tolist())
    for i, (vector, color) in enumerate(zip(search.vectors, search.colors)):
        print(f"point {i}: {color} {vector.tolist()}")
    for problem in problems_in(db, search):
        print("PROBLEM:", problem)
