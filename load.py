import sys

import numpy as np
from qdrant_client import QdrantClient, models

from data import make_data

COLLECTION = "propinqua_first"


def create(client, dim, **options):
    # start empty so old points can't affect the run
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT),
        **options,
    )


def insert(client, vectors, colors):
    points = [
        models.PointStruct(id=i, vector=vectors[i].tolist(), payload={"color": colors[i]})
        for i in range(len(vectors))
    ]
    client.upsert(collection_name=COLLECTION, points=points, wait=True)


def load(client, vectors, colors):
    create(client, vectors.shape[1])
    insert(client, vectors, colors)


def check_stored(client, vectors, colors):
    """Read every point back and compare it with what we sent."""
    stored = client.retrieve(
        collection_name=COLLECTION,
        ids=list(range(len(vectors))),
        with_payload=True,
        with_vectors=True,
    )
    assert client.count(COLLECTION, exact=True).count == len(vectors)
    assert len(stored) == len(vectors)
    for point in stored:
        assert np.array_equal(np.array(point.vector, dtype=np.float32), vectors[point.id])
        assert point.payload == {"color": colors[point.id]}


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    vectors, colors, query = make_data(seed)
    client = QdrantClient(url="http://localhost:6333")
    load(client, vectors, colors)
    check_stored(client, vectors, colors)
    print(f"seed {seed}: stored and read back {len(vectors)} points")
    print("first color:", colors[0], "| first number:", vectors[0][0])
