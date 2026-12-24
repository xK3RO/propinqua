"""Qdrant gives very short vectors a wrong cosine score. See 0001-short-cosine.md."""

from qdrant_client import QdrantClient, models

NAME = "short_cosine"
VECTORS = [[0.0001, 0], [1, 1]]

client = QdrantClient(url="http://localhost:6333")
if client.collection_exists(NAME):
    client.delete_collection(NAME)
client.create_collection(
    NAME, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
)
points = [models.PointStruct(id=i, vector=vector) for i, vector in enumerate(VECTORS)]
client.upsert(NAME, points=points, wait=True)

# Point 0 has the same direction as the query, so it should score 1 and come first.
exact = models.SearchParams(exact=True)
for point in client.query_points(NAME, query=[1, 0], search_params=exact).points:
    print(f"{VECTORS[point.id]} scored {point.score:.4f}")
client.delete_collection(NAME)
