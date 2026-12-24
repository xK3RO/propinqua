import httpx
from qdrant_client import QdrantClient


def connect():
    # By default the client opens a new connection for every local request.
    # A long run makes thousands, which made Docker Desktop on a Mac drop some.
    limits = httpx.Limits(max_keepalive_connections=5, keepalive_expiry=2)
    return QdrantClient(url="http://localhost:6333", limits=limits)
