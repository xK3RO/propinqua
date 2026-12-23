import numpy as np

COLORS = ["red", "green", "blue"]


def make_data(seed, count=1000, dim=16):
    """Same seed, same data. Row number is the point's id."""
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, dim)).astype(np.float32)
    colors = rng.choice(COLORS, size=count).tolist()
    query = rng.normal(size=dim).astype(np.float32)
    return vectors, colors, query
