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
BIT_DISTANCES = {
    "hamming": ("<~>", "bit_hamming_ops", lambda d: -d),
    "jaccard": ("<%%>", "bit_jaccard_ops", lambda d: -d),  # psycopg turns %% into %
}
VECTOR_TYPES = {"full": "vector", "half": "halfvec", "sparse": "sparsevec", "bits": "bit"}
# With a binary index, this many times more results are looked up and then sorted again.
EXTRA = 4
SIGNS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


def make_filter(where, values):
    """Return the filter as SQL, and add the numbers and colors it needs to values."""
    kind, wanted = where
    if kind in ("all", "either"):
        parts = [make_filter(part, values) for part in wanted]
        return "(" + (" AND " if kind == "all" else " OR ").join(parts) + ")"
    if kind in ("price", "added"):
        values += wanted.values()
        return " AND ".join(f"{kind} {SIGNS[op]} %s" for op in wanted)
    if kind in ("tagged", "untagged"):
        values.append(wanted)
        return "tags && %s" if kind == "tagged" else "NOT tags && %s"
    if kind == "is":
        values.append(wanted[0])
        return "color = %s"
    values.append(wanted)
    return "color <> ALL(%s)" if kind == "not" else "color = ANY(%s)"


def as_text(vector):
    return json.dumps(vector.tolist())


def as_sparse_text(vector):
    """Write only the numbers that aren't zero, like {1:0.5,7:2}/16. Places count from 1."""
    filled = ",".join(f"{i + 1}:{vector[i]}" for i in vector.nonzero()[0])
    return f"{{{filled}}}/{len(vector)}"


def as_bit_text(vector):
    return "".join("1" if number else "0" for number in vector)


TEXT_FORMS = {"sparse": as_sparse_text, "bits": as_bit_text}


def as_columns(fields):
    return fields["color"], fields["price"], fields["tags"], fields["added"]


class PgvectorDB:
    compressions = ["none", "half", "binary"]
    storages = ["full", "half", "sparse", "bits"]
    sparse_distances = list(DISTANCES)
    sparse_needs_overlap = False
    known_bugs = {}

    def __init__(self):
        # Prepared statements keep an old plan, so exact search would go on using the
        # index after _choose_plan turns it off. None stops psycopg preparing them.
        self.connection = psycopg.connect(ADDRESS, autocommit=True, prepare_threshold=None)
        self.connection.execute("CREATE EXTENSION IF NOT EXISTS vector")

    def load(self, vectors, fields, distance, storage="full"):
        """half stores each number in 16 bits, and sparse stores only the ones that aren't 0.

        bits stores a bit for each number, so they all have to be 0 or 1.
        """
        self.bits = None
        self.vector_type = VECTOR_TYPES[storage]
        self.column_type = f"{self.vector_type}({vectors.shape[1]})"
        self.as_text = TEXT_FORMS.get(storage, as_text)
        self.operator, self.index_type, self.to_score = (DISTANCES | BIT_DISTANCES)[distance]
        run = self.connection.execute
        run("DROP TABLE IF EXISTS items")
        run(
            "CREATE TABLE items (id int PRIMARY KEY, color text, price int, tags text[], "
            f"added timestamptz, embedding {self.column_type})"
        )
        rows = [
            (i, *as_columns(fields[i]), self.as_text(vectors[i]))
            for i in range(len(vectors))
        ]
        with self.connection.cursor() as cursor:
            cursor.executemany("INSERT INTO items VALUES (%s, %s, %s, %s, %s, %s)", rows)

    def load_indexed(self, vectors, fields, distance, compression="none"):
        """half stores half-size numbers. binary stores whole vectors, but indexes only a
        bit for each number, which says if it is above zero."""
        self.load(vectors, fields, distance, "full" if compression in ("none", "binary") else compression)
        self.bits = f"binary_quantize(embedding)::bit({vectors.shape[1]})" if compression == "binary" else None
        # vector_ip_ops for a vector, halfvec_ip_ops for a halfvec
        kind = self.index_type.replace("vector", self.vector_type)
        indexed = f"({self.bits}) bit_hamming_ops" if self.bits else f"embedding {kind}"
        self.connection.execute(
            f"CREATE INDEX items_hnsw ON items USING hnsw ({indexed}) "
            "WITH (m = 8, ef_construction = 32)"
        )
        self._check_plans(vectors[0])

    def search(self, query, where, limit, offset=0, exact=True, ef=None, worst=None):
        """Return (id, score) pairs, best first. A higher score is always better.

        worst leaves out everything with a lower score.
        """
        self._choose_plan(exact, ef)
        sql, values = self._search_sql(query, where, limit, offset, exact, worst)
        rows = self.connection.execute(sql, values).fetchall()
        return [(row[0], self.to_score(row[1])) for row in rows]

    def search_batch(self, searches):
        """Send many exact searches without waiting in between. See search for the results."""
        self._choose_plan(exact=True, ef=None)
        with self.connection.pipeline():
            cursors = [self.connection.execute(*self._search_sql(*search)) for search in searches]
            answers = [cursor.fetchall() for cursor in cursors]
        return [[(row[0], self.to_score(row[1])) for row in rows] for rows in answers]

    def apply(self, change):
        kind, point_id, fields, vector = change
        run = self.connection.execute
        if kind == "delete":
            run("DELETE FROM items WHERE id = %s", (point_id,))
        elif kind == "edit":
            run(
                "UPDATE items SET color = %s, price = %s, tags = %s, added = %s WHERE id = %s",
                (*as_columns(fields), point_id),
            )
        else:
            run(
                "INSERT INTO items VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE "
                "SET color = EXCLUDED.color, price = EXCLUDED.price, tags = EXCLUDED.tags, "
                "added = EXCLUDED.added, embedding = EXCLUDED.embedding",
                (point_id, *as_columns(fields), self.as_text(vector)),
            )

    def read_points(self, count):
        """Return {id: (fields, vector)} for every stored id below count."""
        rows = self.connection.execute(
            "SELECT id, color, price, tags, added, embedding::text FROM items WHERE id < %s",
            (count,),
        )
        names = ["color", "price", "tags", "added"]
        return {
            i: (dict(zip(names, fields)), np.array(json.loads(vector), dtype=np.float32))
            for i, *fields, vector in rows
        }

    def read_page(self, where, size, after=None):
        """Return up to size matching ids, in order, that come after the id in after."""
        values = [-1 if after is None else after]
        rule = "AND " + make_filter(where, values) if where else ""
        sql = f"SELECT id FROM items WHERE id > %s {rule} ORDER BY id LIMIT %s"
        return [row[0] for row in self.connection.execute(sql, [*values, size])]

    def count(self, where):
        values = []
        rule = "WHERE " + make_filter(where, values) if where else ""
        return self.connection.execute(f"SELECT count(*) FROM items {rule}", values).fetchone()[0]

    def _search_sql(self, query, where, limit, offset=0, exact=True, worst=None):
        text = self.as_text(query)
        values, source = [text], "items"
        if self.bits and not exact:
            source, close = self._close_by_bits(text, where, (limit + offset) * EXTRA)
            values, where = values + close, None
        rules = [make_filter(where, values)] if where else []
        if worst is not None:
            rules.append(f"embedding {self.operator} %s::{self.column_type} <= %s")
            # the same step turns a distance into a score and back
            values += [text, self.to_score(worst)]
        rule = "WHERE " + " AND ".join(rules) if rules else ""
        sql = (
            f"SELECT id, embedding {self.operator} %s::{self.column_type} AS distance FROM {source} "
            f"{rule} ORDER BY distance LIMIT %s OFFSET %s"
        )
        return sql, [*values, limit, offset]

    def _close_by_bits(self, text, where, count):
        """The matching rows whose bits are closest. The real distance still has to sort them."""
        values = []
        rule = "WHERE " + make_filter(where, values) if where else ""
        sql = (
            f"(SELECT * FROM items {rule} ORDER BY {self.bits} <~> "
            f"binary_quantize(%s::{self.column_type}) LIMIT %s) AS close"
        )
        return sql, [*values, text, count]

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
        for exact in (True, False):
            sql, values = self._search_sql(query, None, 10, exact=exact)
            self._choose_plan(exact, None)
            plan = str(self.connection.execute("EXPLAIN " + sql, values).fetchall())
            if ("items_hnsw" in plan) == exact:
                raise RuntimeError(f"wrong plan for exact={exact}: {plan}")
