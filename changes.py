import numpy as np

from data import random_fields


def make_changes(seed, vectors, fields, count=20):
    """Plan random changes as (kind, point_id, fields, vector). Fields of None mean deleted."""
    rng = np.random.default_rng([seed, 2])
    fields = list(fields)
    changes = []
    for _ in range(count):
        point_id = int(rng.integers(len(fields)))
        kind = str(rng.choice(["delete", "edit", "replace"]))
        if fields[point_id] is None:
            kind = "replace"  # the only way to bring a deleted point back
        new = None if kind == "delete" else random_fields(rng)
        vector = None
        if kind == "replace":
            # shuffle another point's numbers, so the new vector is just as hard to search
            vector = rng.permutation(vectors[rng.integers(len(vectors))])
        fields[point_id] = new
        changes.append((kind, point_id, new, vector))
    return changes


def apply_locally(change, vectors, fields):
    kind, point_id, new, vector = change
    fields[point_id] = new
    if kind == "replace":
        vectors[point_id] = vector
