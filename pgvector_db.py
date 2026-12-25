import json

import numpy as np
import psycopg

ADDRESS = "postgresql://postgres:propinqua@localhost:5433/postgres"

# distance: (operator, index type, how to turn it into a score where higher is better)
DISTANCES = {
    "dot": ("<#>", "vector_ip_ops", lambda d: -d),  # <#> is the negative dot product
    "cosine": ("<=>", "vector_cosine_ops", lambda d: 1 - d),
    "euclid": ("<->", "vector_l2_ops", lambda d: -d),
    "manhattan": ("<+>", "vector_l1_ops", lambda d: -d),
}
FILTERS = {
    "is": "WHERE color = (%(colors)s::text[])[1]",
    "any": "WHERE color = ANY(%(colors)s)",
    "not": "WHERE color <> ALL(%(colors)s)",
}


def as_text(vector):
    return json.dumps(vector.tolist())


class PgvectorDB:
    compressions = ["none"]
    known_bugs = {}

    def __init__(self):
        # Prepared statements keep an old plan, so exact search would go on using the
        # index after _choose_plan turns it off. None stops psycopg preparing them.
        self.connection = psycopg.connect(ADDRESS, autocommit=True, prepare_threshold=None)
        self.connection.execute("CREATE EXTENSION IF NOT EXISTS vector")

    def load(self, vectors, fields, distance):
        self.operator, self.index_type, self.to_score = DISTANCES[distance]
        run = self.connection.execute
        run("DROP TABLE IF EXISTS items")
        run(
            "CREATE TABLE items (id int PRIMARY KEY, color text, "
            f"embedding vector({vectors.shape[1]}))"
        )
        rows = [(i, fields[i]["color"], as_text(vectors[i])) for i in range(len(vectors))]
        with self.connection.cursor() as cursor:
            cursor.executemany("INSERT INTO items VALUES (%s, %s, %s)", rows)

    def load_indexed(self, vectors, fields, distance, compression="none"):
        self.load(vectors, fields, distance)
        self.connection.execute(
            f"CREATE INDEX items_hnsw ON items USING hnsw (embedding {self.index_type}) "
            "WITH (m = 8, ef_construction = 32)"
        )
        self._check_plans(vectors[0])

    def search(self, query, where, limit, exact=True, ef=None):
        """Return (id, score) pairs, best first. A higher score is always better."""
        self._choose_plan(exact, ef)
        rows = self.connection.execute(*self._search_sql(query, where, limit)).fetchall()
        return [(row[0], self.to_score(row[1])) for row in rows]

    def apply(self, change):
        kind, point_id, fields, vector = change
        run = self.connection.execute
        if kind == "delete":
            run("DELETE FROM items WHERE id = %s", (point_id,))
        elif kind == "edit":
            run("UPDATE items SET color = %s WHERE id = %s", (fields["color"], point_id))
        else:
            run(
                "INSERT INTO items VALUES (%s, %s, %s) ON CONFLICT (id) DO UPDATE "
                "SET color = EXCLUDED.color, embedding = EXCLUDED.embedding",
                (point_id, fields["color"], as_text(vector)),
            )

    def read_points(self, count):
        """Return {id: (fields, vector)} for every stored id below count."""
        rows = self.connection.execute(
            "SELECT id, color, embedding::text FROM items WHERE id < %s", (count,)
        )
        return {
            i: ({"color": color}, np.array(json.loads(vector), dtype=np.float32))
            for i, color, vector in rows
        }

    def _search_sql(self, query, where, limit):
        kind, colors = where or (None, None)
        sql = (
            f"SELECT id, embedding {self.operator} %(query)s::vector AS distance FROM items "
            f"{FILTERS.get(kind, '')} ORDER BY distance LIMIT %(limit)s"
        )
        return sql, {"query": as_text(query), "colors": colors, "limit": limit}

    def _choose_plan(self, exact, ef):
        """Exact search must not use the index, and approximate search must."""
        run = self.connection.execute
        run(f"SET enable_indexscan = {'off' if exact else 'on'}")
        run(f"SET enable_seqscan = {'on' if exact else 'off'}")
        # strict_order keeps results in order, relaxed_order may not
        run("SET hnsw.iterative_scan = strict_order")
        run(f"SET hnsw.ef_search = {int(ef or 40)}")

    def _check_plans(self, query):
        """Ask Postgres which plan it picks, in case the settings stop working."""
        sql, values = self._search_sql(query, None, 10)
        for exact in (True, False):
            self._choose_plan(exact, None)
            plan = str(self.connection.execute("EXPLAIN " + sql, values).fetchall())
            if ("items_hnsw" in plan) == exact:
                raise RuntimeError(f"wrong plan for exact={exact}: {plan}")
