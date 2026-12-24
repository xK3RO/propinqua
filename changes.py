import numpy as np

from data import COLORS


def make_changes(seed, vectors, colors, count=20):
    """Plan random changes. A color of None means the point is deleted."""
    rng = np.random.default_rng([seed, 2])
    colors = list(colors)
    changes = []
    for _ in range(count):
        point_id = int(rng.integers(len(colors)))
        kind = str(rng.choice(["delete", "recolor", "replace"]))
        if colors[point_id] is None:
            kind = "replace"  # the only way to bring a deleted point back
        color = None if kind == "delete" else str(rng.choice(COLORS))
        vector = None
        if kind == "replace":
            # shuffle another point's numbers, so the new vector is just as hard to search
            vector = rng.permutation(vectors[rng.integers(len(vectors))])
        colors[point_id] = color
        changes.append((kind, point_id, color, vector))
    return changes


def apply_locally(change, vectors, colors):
    kind, point_id, color, vector = change
    colors[point_id] = color
    if kind == "replace":
        vectors[point_id] = vector
