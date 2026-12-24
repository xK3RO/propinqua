# Propinqua

Finds wrong answers in vector databases.

Vector databases return the stored items closest to a query. They usually take
shortcuts, so a wrong answer can look like an approximate one. Propinqua makes
searches from a seed, works out the right answer itself, and reports any
difference. The same seed always makes the same search.

## What works today

This is an early version. It tests one database, Qdrant, with or without a
filter on one field. It covers exact search, approximate (HNSW) search, and
compressed vectors (scalar, binary, product and turbo quantization).

For each seed, the exact search check stores 1,000 vectors, runs one search, and
checks that:

- the number of results is right
- no result appears twice
- every result matches the filter
- every score matches the real dot product, within rounding error
- the results are in the right order

It also deletes, replaces and recolors random points, then searches again. After
each batch of changes it reads every point back, so a deleted point that is
still there, or an update that got lost, is reported.

Approximate search is allowed to miss some of the best results, so a miss is not
reported as a bug. These rules still have to hold, before and after a batch of
deletes and updates: no duplicates, no more results than asked for, every result
matches the filter, scores are correct, and results are in order. The share of
best results it found (recall) is printed for information. Qdrant can build its
index a little differently each time, so recall can change between runs.

It has not found a Qdrant bug so far. It does not test other databases
yet, or the estimated scores Qdrant gives when it searches compressed vectors
without rescoring.

## Run it

You need Docker and Python 3.12 or newer. On Mac or Linux:

    docker run -d --rm --name propinqua-qdrant -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.21.0
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python sweep.py

`sweep.py` checks seeds 0 to 99. Use `sweep.py 10` for only the first 10.
It ends with a line like `100 of 100 seeds matched`.

`churn.py` checks 20 seeds with deletes and updates mixed in, five batches of 20
changes each.

`approx.py` checks approximate search, with 5 seeds for each kind of compression
and 5 without. Recall is often low with compression, which is expected. It uses
low index thresholds so that Qdrant builds its HNSW index for only 1,000 points.

`compare.py 0` shows one red, top 10 search next to the brute-force answer.

To stop Qdrant and delete the test data:

    docker stop propinqua-qdrant

## Tests

    .venv/bin/python -m pytest

The tests plant wrong answers and lose deletes and updates on purpose, then make
sure the checks notice. They need Qdrant running. GitHub runs them on every push.

## Files

- `data.py` makes the vectors, colors and query from a seed
- `cases.py` picks the filter and limit from a seed
- `connect.py` opens the connection to Qdrant
- `load.py` puts the data into Qdrant
- `brute_force.py` works out the right answer without Qdrant
- `compare.py` lists every difference between the two answers
- `sweep.py` runs many seeds
- `tests/` makes sure the checks catch planted mistakes
- `changes.py` plans deletes and updates from a seed and applies them
- `churn.py` searches after each batch of changes
- `compress.py` lists the kinds of compression to test
- `approx.py` checks approximate search against the rules that must always hold

## Earlier work

- [SQLancer](https://github.com/sqlancer/sqlancer) finds logic bugs in SQL
  databases and is the model for this project.
- [Toward Understanding Bugs in Vector Database Management Systems](https://arxiv.org/abs/2506.02617)
  studied 1,463 confirmed bugs and called for new testing tools.

## License

Apache 2.0
