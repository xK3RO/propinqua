"""Qdrant ranks points with several vectors by squared distances. See 0002-multivector-order.md."""

from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://localhost:6333")
name = "propinqua_finding"
if client.collection_exists(name):
    client.delete_collection(name)
client.create_collection(
    name,
    vectors_config=models.VectorParams(
        size=2,
        distance=models.Distance.EUCLID,
        multivector_config=models.MultiVectorConfig(
            comparator=models.MultiVectorComparator.MAX_SIM
        ),
    ),
)
points = {
    1: [[3.0, 0.0], [103.0, 0.0]],  # 3 away from both vectors in the search
    2: [[0.0, 0.0], [105.0, 0.0]],  # 0 away from one and 5 from the other
}
client.upsert(name, [models.PointStruct(id=i, vector=rows) for i, rows in points.items()], wait=True)

sums = {1: 3 + 3, 2: 0 + 5}
params = models.SearchParams(exact=True)
result = client.query_points(name, query=[[0.0, 0.0], [100.0, 0.0]], search_params=params)
for place, point in enumerate(result.points, start=1):
    print(f"place {place}: point {point.id}, score {point.score:.4f}, distances add up to {sums[point.id]}")
client.delete_collection(name)
