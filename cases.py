from datetime import timedelta, timezone
from typing import NamedTuple

import numpy as np

from brute_force import DISTANCES
from data import NEW_YEAR, SHAPES

DAY = timedelta(days=1)

# None means no filter. No point is purple, so that search should come back empty.
FILTERS = [
    None,
    ("is", ["red"]),
    ("is", ["purple"]),
    ("any", ["red", "blue"]),
    ("any", ["purple", "green"]),
    ("not", ["red"]),
    ("not", ["purple"]),
    ("not", ["red", "blue"]),
    ("price", {"gte": 0, "lt": 10}),
    ("price", {"gt": 0, "lte": 10}),
    ("price", {"lt": 0}),
    ("price", {"gte": 7, "lte": 7}),
    ("price", {"gt": 7, "lt": 8}),  # no whole number fits
    ("added", {"gte": NEW_YEAR}),
    ("added", {"gt": NEW_YEAR - DAY, "lte": NEW_YEAR}),
    # the same moment as New Year in UTC, written in another time zone
    ("added", {"lt": NEW_YEAR.astimezone(timezone(-5 * DAY / 24))}),
    ("added", {"gt": NEW_YEAR + 9 * DAY}),
    ("tagged", ["sale"]),
    ("tagged", ["new", "rare"]),
    ("tagged", ["old"]),  # no point has this tag
    ("untagged", ["sale"]),
    ("untagged", ["new", "sale", "rare"]),
    ("all", [("tagged", ["new"]), ("tagged", ["rare"]), ("untagged", ["sale"])]),
    ("either", [("untagged", ["new", "sale"]), ("price", {"gt": 15})]),
    ("all", [("is", ["red"]), ("price", {"gte": 10})]),
    ("all", [("not", ["red"]), ("price", {"gt": -5, "lt": 5})]),
    ("either", [("is", ["blue"]), ("price", {"lt": 0})]),
    ("either", [("not", ["red", "blue"]), ("price", {"gt": 19})]),
    ("either", [("added", {"lt": NEW_YEAR - DAY}), ("tagged", ["rare"])]),
    ("all", [("price", {"gte": 0}), ("either", [("is", ["red"]), ("price", {"lt": 5})])]),
]
# 1000 is as many points as there are
LIMITS = [1, 2, 10, 100, 1000]
# how many of the best results to skip, like asking for page 2
OFFSETS = [0, 0, 1, 10, 100]
# numbers per vector. Databases use different code for short vectors, long ones and leftovers.
DIMS = [2, 7, 16, 33, 64, 131]


class Case(NamedTuple):
    shape: str
    distance: str
    where: tuple | None
    limit: int
    offset: int
    dim: int


def pick(rng, options):
    return options[rng.integers(len(options))]


def make_case(seed):
    """Pick what to search and how. Same seed, same case."""
    # [seed, 1] keeps these choices separate from the ones in data.py
    rng = np.random.default_rng([seed, 1])
    return Case(
        pick(rng, SHAPES),
        pick(rng, list(DISTANCES)),
        pick(rng, FILTERS),
        pick(rng, LIMITS),
        pick(rng, OFFSETS),
        pick(rng, DIMS),
    )
