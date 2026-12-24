import numpy as np

from data import COLORS

# no point is purple, so that search should come back empty
SEARCH_COLORS = COLORS + ["purple"]
# 1000 is more than any one color has
LIMITS = [1, 2, 10, 100, 1000]


def make_case(seed):
    """Pick a filter color and a limit. Same seed, same case."""
    # [seed, 1] keeps these choices separate from the ones in data.py
    rng = np.random.default_rng([seed, 1])
    color = str(rng.choice(SEARCH_COLORS))
    limit = int(rng.choice(LIMITS))
    return color, limit
