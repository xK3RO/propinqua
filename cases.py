from typing import NamedTuple

import numpy as np

from brute_force import DISTANCES
from data import SHAPES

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
]
# 1000 is as many points as there are
LIMITS = [1, 2, 10, 100, 1000]


class Case(NamedTuple):
    shape: str
    distance: str
    where: tuple | None
    limit: int


def pick(rng, options):
    return options[rng.integers(len(options))]


def make_case(seed):
    """Pick what to search and how. Same seed, same case."""
    # [seed, 1] keeps these choices separate from the ones in data.py
    rng = np.random.default_rng([seed, 1])
    return Case(
        pick(rng, SHAPES), pick(rng, list(DISTANCES)), pick(rng, FILTERS), pick(rng, LIMITS)
    )
