import sys

from pgvector_db import PgvectorDB
from qdrant_db import QdrantDB

DATABASES = {"qdrant": QdrantDB, "pgvector": PgvectorDB}


def known_bug(db, case, recheck):
    """Return the link to a reported bug, if it explains everything that went wrong.

    recheck(formula) repeats the check with the right answers worked out by that formula.
    """
    link, formula = db.known_bugs.get(case.distance, ("", None))
    return link if formula and not recheck(formula) else ""


def report(db, seed, case, problems, recheck):
    """Print what went wrong. Return True only if it isn't a known bug."""
    if not problems:
        return False
    link = known_bug(db, case, recheck)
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
