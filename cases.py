import numpy as np

from data import COLORS

# None means no filter. No point is purple, so that search should come back empty.
SEARCH_COLORS = COLORS + ["purple", None]
# 1000 is as many points as there are
LIMITS = [1, 2, 10, 100, 1000]


def make_case(seed):
    """Pick a filter color and a limit. Same seed, same case."""
    # [seed, 1] keeps these choices separate from the ones in data.py
    rng = np.random.default_rng([seed, 1])
    color = SEARCH_COLORS[rng.integers(len(SEARCH_COLORS))]
    limit = int(rng.choice(LIMITS))
    return color, limit
