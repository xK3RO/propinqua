# Propinqua

Finds wrong answers in vector databases.

Vector databases return the stored items closest to a query. They usually take
shortcuts, so a wrong answer can look like an approximate one. Propinqua makes
searches from a seed, works out the right answer itself, and reports any
difference. The same seed always makes the same search.

## What works today

This is an early version. So far it has found one real bug, in Qdrant, which other
people had already reported: [wrong scores for short vectors](findings/0001-short-cosine.md).
It also found [a case where a known shortcut in Qdrant changes the order of the
results](findings/0002-multivector-order.md).

| | Qdrant 1.21.0 | pgvector 1.0.0 |
|---|---|---|
| Exact search | yes | yes |
| Many exact searches in one batch | yes | yes |
| Approximate (HNSW) search | yes | yes |
| Deletes and updates | yes | yes |
| Compressed vectors | scalar, binary, product, turbo | binary |

Each seed picks a mix of:

- **size:** vectors of 2 to 131 numbers
- **data:** 1,000 vectors that are plain random numbers, copies of each other,
  full of ties, mostly zeros, very different in length, huge or tiny
- **distance:** dot product, cosine, Euclidean or Manhattan
- **filter:** none, one color, any of several colors, not certain colors, a price
  range, a time range, any of several tags, none of several tags, or a mix of these
  joined with "and" or "or". Some points have no price, time or tags. The times are
  in different time zones, and often a microsecond away from a full hour.
- **limit:** from 1 to all 1,000
- **offset:** how many of the best results to skip, from 0 to 100

**Exact search** has to match the brute-force answer:

- the number of results is right
- no result appears twice
- every result matches the filter
- every score matches the real one, within rounding error
- the results are in the right order

**Approximate search** is allowed to miss some of the best results, so a miss is
not reported as a bug. Everything else on that list still has to hold, and there
can't be more results than asked for. The share of best results it found (recall)
is printed for information. It can change between runs, because a database can
build its index a little differently each time.

With compressed vectors, both databases find more results than they need and then sort those
again by their real distance. In pgvector that takes an index on one bit per number and a
search around a search, [as its guide shows](https://github.com/pgvector/pgvector#binary-quantization).

**A limit on the score** leaves out results that are too far away, even if there are fewer
than asked for. It is checked with exact and approximate search. The limit always falls in
a gap between two scores, since a result exactly on it could go either way after rounding.

**Deletes and updates** are mixed in with searches. Every point is read back too,
so a deleted point that is still there, or an update that got lost, is reported.

**Pages** are how you read every matching point without a search, some at a time.
Each point has to appear exactly once and in order, and the count has to be right.
Then points are deleted, edited and replaced between pages, and the ones that were
left alone still have to appear exactly once.

**Sorted pages** are read in the order of the price or the time instead of the id, from
the lowest or the highest value on. Many points share a price, so one page often ends
between two points with the same price. This is only for Qdrant, since pgvector leaves
sorting to Postgres.

**Half-size numbers** (16-bit floats) are searched the same way as exact search. The
right answer is worked out from the rounded numbers, since those are what is stored.
Huge and tiny vectors are left out, because 16 bits can't hold them. They are checked in
approximate search too.

**Whole numbers** from 0 to 255 fit in one byte each, and are searched the same way as
exact search, without and with an index. Approximate search is checked too. This is only for
Qdrant, since pgvector has no such type.

**Several vectors per point** are how some text models describe a document, with one
vector for each word. A search has several vectors too. For each of those, the point's
best score counts, and those are added up. They are searched without and with an index too.
This is only for Qdrant.

**Sparse vectors** have up to 3,000 numbers, but only the ones that aren't zero are
stored. Qdrant has only the dot product for these, and leaves out points that have
no filled place in common with the query. pgvector does all four distances.

**Vectors of bits** hold only zeros and ones, and are often a smaller copy of a bigger
vector. The distance is the number of bits that differ (Hamming), or the share of set
bits that the two don't have in common (Jaccard). Exact and approximate search are both
checked, before and after changes. This is only for pgvector.

Not tested yet: filters on words in a text, and the estimated scores Qdrant
gives when it searches compressed vectors without rescoring.

## Run it

You need Docker and Python 3.12 or newer. On Mac or Linux:

    docker compose up -d --wait
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python sweep.py

It should end with `0 new mismatches`. Seeds that hit a bug already listed in
`findings/` are shown, but not counted as new.

Every script takes a number and a database, such as `sweep.py 10 pgvector`. The
database is `qdrant` if you leave it out.

| Script | What it does | Number |
|---|---|---|
| `compare.py` | shows one search next to the brute-force answer | seed, 0 by default |
| `sweep.py` | exact search | how many seeds, 100 by default |
| `batch.py` | many exact searches sent in one go | how many seeds, 20 by default |
| `half.py` | exact search on vectors stored as 16-bit floats | how many seeds, 20 by default |
| `whole.py` | exact search on vectors stored as bytes (Qdrant only) | how many seeds, 20 by default |
| `multi.py` | exact search on points with several vectors each (Qdrant only) | how many seeds, 20 by default |
| `sparse.py` | exact search on vectors that are mostly zeros | how many seeds, 20 by default |
| `bits.py` | exact and approximate search on vectors of bits (pgvector only) | how many seeds, 20 by default |
| `within.py` | exact and approximate search for results with a good enough score | how many seeds, 20 by default |
| `churn.py` | exact search after deletes and updates | how many seeds, 20 by default |
| `pages.py` | every matching point, read page by page | how many seeds, 20 by default |
| `ordered.py` | every matching point, sorted by price or time (Qdrant only) | how many seeds, 20 by default |
| `approx.py` | approximate search, for each kind of compression and for 16-bit floats | how many seeds, 10 by default |
| `shrink.py` | cuts a mismatch from `sweep.py` down to its smallest form | seed |

Run one script at a time for each database, because they share one table.

To stop the databases and delete the test data:

    docker compose down

## Tests

    .venv/bin/python -m pytest

The tests plant wrong answers and lose deletes and updates on purpose, then make
sure the checks notice. They also shrink a planted bug. They need both databases
running. GitHub runs them on
every push.

## How it fits together

- `data.py` makes the vectors, colors, prices, tags, times and query from a seed
- `cases.py` picks the filter, limit, offset and vector size from a seed
- `changes.py` plans deletes and updates from a seed
- `brute_force.py` works out the right answer without a database
- `shrink.py` keeps trying simpler versions of a search that still go wrong
- `compare.py` holds the rules that decide if an answer is wrong
- `qdrant_db.py` and `pgvector_db.py` are the only files that talk to a database
- `databases.py` lists them
- `findings/` has one page for each bug found

To add a database, write a class with the same methods as `PgvectorDB` and add it
to `databases.py`.

## Earlier work

- [SQLancer](https://github.com/sqlancer/sqlancer) finds logic bugs in SQL
  databases and is the model for this project.
- [Toward Understanding Bugs in Vector Database Management Systems](https://arxiv.org/abs/2506.02617)
  studied 1,463 confirmed bugs and called for new testing tools.

## License

Apache 2.0
