import numpy as np

COLORS = ["red", "green", "blue"]
TAGS = ["new", "sale", "rare"]
SHAPES = ["plain", "copies", "ties", "sparse", "mixed", "huge", "tiny"]


def make_data(seed, shape="plain", count=1000, dim=16):
    """Same seed, same data. Row number is the point's id.

    fields has one dict per point, with everything stored next to its vector.
    """
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(count, dim))
    colors = rng.choice(COLORS, size=count).tolist()
    query = rng.normal(size=dim)
    rows = reshape(rng, shape, np.vstack([vectors, query])).astype(np.float32)
    # a separate generator, so adding prices and tags left the vectors as they were
    prices = np.random.default_rng([seed, 4])
    tags = np.random.default_rng([seed, 6])
    fields = [
        {"color": color, "price": random_price(prices), "tags": random_tags(tags)}
        for color in colors
    ]
    return rows[:-1], fields, rows[-1]


def random_fields(rng):
    return {
        "color": str(rng.choice(COLORS)),
        "price": random_price(rng),
        "tags": random_tags(rng),
    }


def random_tags(rng):
    """From none to all of the tags, in any order."""
    return [str(tag) for tag in rng.permutation(TAGS)[: rng.integers(len(TAGS) + 1)]]


def random_price(rng):
    """A whole number from -5 to 20. Some points have none."""
    return None if rng.random() < 0.1 else int(rng.integers(-5, 21))


def reshape(rng, shape, rows):
    """Turn plain random rows into a kind that is harder to search."""
    count, dim = rows.shape
    if shape == "copies":  # only 10 different vectors
        return rows[rng.integers(10, size=count)]
    if shape == "ties":  # small whole numbers, so many scores are equal
        return never_zero(rng.integers(-2, 3, size=rows.shape))
    if shape == "sparse":  # mostly zeros
        return never_zero(rows * (rng.random(rows.shape) < 0.1))
    if shape == "mixed":  # some vectors much longer than others
        return rows * 10 ** rng.uniform(-3, 3, size=(count, 1))
    if shape == "huge":
        return rows * 1e15
    if shape == "tiny":
        return rows * 1e-15
    return rows


def never_zero(rows):
    """Cosine distance is undefined for an all-zero vector, so avoid them."""
    rows[~rows.any(axis=1), 0] = 1
    return rows
