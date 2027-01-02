import time
from datetime import datetime

import httpx
import numpy as np
from qdrant_client import QdrantClient, models

COLLECTION = "propinqua_first"

# Qdrant can search small, lossy copies of the vectors instead of the originals.
COMPRESSIONS = {
    "none": None,
    "scalar": models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8)
    ),
    "binary": models.BinaryQuantization(binary=models.BinaryQuantizationConfig()),
    "product": models.ProductQuantization(
        product=models.ProductQuantizationConfig(compression=models.CompressionRatio.X16)
    ),
    "turbo": models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig()),
}

DISTANCES = {
    "dot": models.Distance.DOT,
    "cosine": models.Distance.COSINE,
    "euclid": models.Distance.EUCLID,
    "manhattan": models.Distance.MANHATTAN,
}

DATATYPES = {
    "full": models.Datatype.FLOAT32,
    "half": models.Datatype.FLOAT16,
    "bytes": models.Datatype.UINT8,
}

# For each vector in the search, add up the best score among the point's vectors.
MAX_SIM = models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)

# A sparse vector has to have a name. Its only distance is the dot product.
SPARSE_NAME = "sparse"
SPARSE = {"vectors_config": {}, "sparse_vectors_config": {SPARSE_NAME: models.SparseVectorParams()}}

FIELD_TYPES = {
    "color": models.PayloadSchemaType.KEYWORD,
    "price": models.PayloadSchemaType.INTEGER,
    "tags": models.PayloadSchemaType.KEYWORD,
    "added": models.PayloadSchemaType.DATETIME,
}


def make_filter(where):
    if where is None:
        return None
    kind, wanted = where
    if kind == "all":
        return models.Filter(must=[make_filter(part) for part in wanted])
    if kind == "either":
        return models.Filter(should=[make_filter(part) for part in wanted])
    if kind == "price":
        rule = models.FieldCondition(key="price", range=models.Range(**wanted))
        return models.Filter(must=[rule])
    if kind == "added":
        rule = models.FieldCondition(key="added", range=models.DatetimeRange(**wanted))
        return models.Filter(must=[rule])
    if kind in ("tagged", "untagged"):
        # on a list, this matches if any item does
        rule = models.FieldCondition(key="tags", match=models.MatchAny(any=wanted))
        return models.Filter(**{"must" if kind == "tagged" else "must_not": [rule]})
    if kind == "is":
        rule = models.FieldCondition(key="color", match=models.MatchValue(value=wanted[0]))
        return models.Filter(must=[rule])
    rule = models.FieldCondition(key="color", match=models.MatchAny(any=wanted))
    return models.Filter(must_not=[rule]) if kind == "not" else models.Filter(must=[rule])


def as_sparse(vector):
    """Keep only the numbers that aren't zero, and where they were."""
    places = vector.nonzero()[0]
    return models.SparseVector(indices=places.tolist(), values=vector[places].tolist())


def as_payload(fields):
    """Qdrant stores JSON, so a time has to be text."""
    added = fields["added"]
    return {**fields, "added": added and added.isoformat()}


def as_fields(payload):
    # setting a field to null removes it, so fill missing fields back in as None
    fields = {name: payload.get(name) for name in FIELD_TYPES}
    return {**fields, "added": fields["added"] and datetime.fromisoformat(fields["added"])}


class QdrantDB:
    compressions = [*COMPRESSIONS, "half"]
    storages = [*DATATYPES, "sparse", "multi"]
    sparse_distances = ["dot"]
    sparse_needs_overlap = True
    # distance: (report, the wrong formula Qdrant uses). See findings/ for details.
    known_bugs = {"cosine": ("https://github.com/qdrant/qdrant/issues/10465", "short_cosine")}

    def __init__(self):
        # By default the client opens a new connection for every local request.
        # A long run makes thousands, which made Docker Desktop on a Mac drop some.
        limits = httpx.Limits(max_keepalive_connections=5, keepalive_expiry=2)
        self.client = QdrantClient(url="http://localhost:6333", limits=limits)

    def load(self, vectors, fields, distance, storage="full"):
        """half stores each number in 16 bits, and bytes in 8, as a whole number from 0 to 255.

        sparse stores only the numbers that aren't 0. multi takes several vectors for each point.
        """
        self._create(vectors[0].shape[-1], distance, storage)
        self._insert(vectors, fields)

    def load_indexed(self, vectors, fields, distance, compression="none"):
        """Load the data with settings that force Qdrant to build its HNSW index.

        compression can also be a way to store the vectors, such as bytes. See load.
        """
        self._create(
            vectors[0].shape[-1],
            distance,
            storage="full" if compression in COMPRESSIONS else compression,
            # low thresholds (in kB), since small collections are normally not indexed
            hnsw_config=models.HnswConfigDiff(m=8, ef_construct=32, full_scan_threshold=10),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=1, default_segment_number=1
            ),
            quantization_config=COMPRESSIONS.get(compression),
        )
        self.index_fields()
        self._insert(vectors, fields)
        self._wait_for_index(len(vectors))

    def search(self, query, where, limit, offset=0, exact=True, ef=None, worst=None):
        """Return (id, score) pairs, best first. A higher score is always better.

        worst leaves out everything with a lower score.
        """
        request = self._request(query, where, limit, offset, exact, ef)
        result = self.client.query_points(
            COLLECTION,
            query=request.query,
            using=request.using,
            query_filter=request.filter,
            search_params=request.params,
            limit=limit,
            offset=offset,
            score_threshold=None if worst is None else self._sign() * worst,
        )
        return self._read(result)

    def search_batch(self, searches):
        """Run many exact searches in one request. Each is (query, where, limit, offset)."""
        requests = [self._request(*search) for search in searches]
        return [self._read(result) for result in self.client.query_batch_points(COLLECTION, requests)]

    def _request(self, query, where, limit, offset=0, exact=True, ef=None):
        return models.QueryRequest(
            query=as_sparse(query) if self.sparse else query.tolist(),
            using=SPARSE_NAME if self.sparse else None,
            filter=make_filter(where),
            params=models.SearchParams(
                exact=exact,
                hnsw_ef=ef,
                # if vectors are compressed, final scores must come from the originals
                quantization=models.QuantizationSearchParams(rescore=True),
            ),
            limit=limit,
            offset=offset,
        )

    def _stored(self, vector):
        return {SPARSE_NAME: as_sparse(vector)} if self.sparse else vector.tolist()

    def _sign(self):
        """Qdrant's score for these two is the distance, where lower is better."""
        return -1 if self.distance in ("euclid", "manhattan") else 1

    def _read(self, result):
        return [(point.id, self._sign() * point.score) for point in result.points]

    def apply(self, change):
        kind, point_id, fields, vector = change
        if kind == "delete":
            self.client.delete(COLLECTION, points_selector=[point_id], wait=True)
        elif kind == "edit":
            self.client.set_payload(COLLECTION, payload=as_payload(fields), points=[point_id], wait=True)
        else:
            point = models.PointStruct(id=point_id, vector=self._stored(vector), payload=as_payload(fields))
            self.client.upsert(COLLECTION, points=[point], wait=True)

    def read_points(self, count):
        """Return {id: (fields, vector)} for every stored id below count."""
        points = self.client.retrieve(
            COLLECTION, ids=list(range(count)), with_payload=True, with_vectors=True
        )
        return {
            point.id: (as_fields(point.payload), np.array(point.vector, dtype=np.float32))
            for point in points
        }

    def read_page(self, where, size, after=None):
        """Return up to size matching ids, in order, that come after the id in after."""
        start = None if after is None else after + 1
        points, _ = self.client.scroll(
            COLLECTION,
            scroll_filter=make_filter(where),
            limit=size,
            offset=start,
            with_payload=False,
        )
        return [point.id for point in points]

    def read_sorted(self, where, field, descending, size, start=None, skip=()):
        """Return up to size (id, value) pairs sorted by a field, from the value in start on.

        Needs index_fields first. Points without a value are left out.
        """
        rules = [make_filter(where)] if where else []
        done = [models.HasIdCondition(has_id=list(skip))] if skip else []
        points, _ = self.client.scroll(
            COLLECTION,
            scroll_filter=models.Filter(must=rules, must_not=done),
            limit=size,
            order_by=models.OrderBy(
                key=field,
                direction=models.Direction.DESC if descending else models.Direction.ASC,
                start_from=start,
            ),
            with_payload=True,
        )
        return [(point.id, as_fields(point.payload)[field]) for point in points]

    def index_fields(self):
        for field, kind in FIELD_TYPES.items():
            self.client.create_payload_index(COLLECTION, field, field_schema=kind, wait=True)

    def count(self, where):
        return self.client.count(COLLECTION, count_filter=make_filter(where), exact=True).count

    def _create(self, dim, distance, storage="full", **options):
        self.distance = distance
        self.sparse = storage == "sparse"
        # start empty so old points can't affect the run
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        dense = models.VectorParams(
            size=dim,
            distance=DISTANCES[distance],
            datatype=DATATYPES.get(storage),
            multivector_config=MAX_SIM if storage == "multi" else None,
        )
        self.client.create_collection(
            collection_name=COLLECTION,
            **(SPARSE if self.sparse else {"vectors_config": dense}),
            **options,
        )

    def _insert(self, vectors, fields):
        points = [
            models.PointStruct(id=i, vector=self._stored(vectors[i]), payload=as_payload(fields[i]))
            for i in range(len(vectors))
        ]
        self.client.upsert(collection_name=COLLECTION, points=points, wait=True)

    def _wait_for_index(self, count, seconds=30):
        deadline = time.time() + seconds
        while time.time() < deadline:
            info = self.client.get_collection(COLLECTION)
            if info.status == "green" and info.indexed_vectors_count >= count:
                return
            time.sleep(0.1)
        raise RuntimeError("Qdrant did not finish its index in time")
