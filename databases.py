import sys

from pgvector_db import PgvectorDB
from qdrant_db import QdrantDB

DATABASES = {"qdrant": QdrantDB, "pgvector": PgvectorDB}


def read_command(default_number):
    """Read "script.py [number] [database]" and connect to the database."""
    number = int(sys.argv[1]) if len(sys.argv) > 1 else default_number
    name = sys.argv[2] if len(sys.argv) > 2 else "qdrant"
    if name not in DATABASES:
        sys.exit(f"unknown database {name}, pick one of: {', '.join(DATABASES)}")
    return number, DATABASES[name]()
