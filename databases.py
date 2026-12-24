import sys

from pgvector_db import PgvectorDB
from qdrant_db import QdrantDB

DATABASES = {"qdrant": QdrantDB, "pgvector": PgvectorDB}


def known_bug(db, case):
    """Return the link to a reported bug that explains wrong answers in this case."""
    return db.known_bugs.get((case.shape, case.distance), "")


def report(db, seed, case, problems):
    """Print what went wrong. Return True only if it isn't a known bug."""
    if not problems:
        return False
    link = known_bug(db, case)
    print(f"seed {seed}: {'known bug, ' + link if link else 'MISMATCH'}, {case}")
    if not link:
        for problem in problems[:5]:
            print("  ", problem)
    return not link


def read_command(default_number):
    """Read "script.py [number] [database]" and connect to the database."""
    number = int(sys.argv[1]) if len(sys.argv) > 1 else default_number
    name = sys.argv[2] if len(sys.argv) > 2 else "qdrant"
    if name not in DATABASES:
        sys.exit(f"unknown database {name}, pick one of: {', '.join(DATABASES)}")
    return number, DATABASES[name]()
