import numpy as np
from qdrant_client import models

from data import COLORS
from load import COLLECTION


def make_changes(seed, colors, dim=16, count=20):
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
        vector = rng.normal(size=dim).astype(np.float32) if kind == "replace" else None
        colors[point_id] = color
        changes.append((kind, point_id, color, vector))
    return changes


def apply_locally(change, vectors, colors):
    kind, point_id, color, vector = change
    colors[point_id] = color
    if kind == "replace":
        vectors[point_id] = vector


def apply_to_qdrant(client, change):
    kind, point_id, color, vector = change
    if kind == "delete":
        client.delete(COLLECTION, points_selector=[point_id], wait=True)
    elif kind == "recolor":
        client.set_payload(COLLECTION, payload={"color": color}, points=[point_id], wait=True)
    else:
        point = models.PointStruct(
            id=point_id, vector=vector.tolist(), payload={"color": color}
        )
        client.upsert(COLLECTION, points=[point], wait=True)
