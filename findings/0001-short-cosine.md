# Qdrant gives very short vectors a wrong cosine score

**Database:** Qdrant 1.21.0, checked December 24, 2026
**Status:** already reported by other people as
[qdrant#10465](https://github.com/qdrant/qdrant/issues/10465). Propinqua found it
on its own, but was not first. Don't report it again.

## What goes wrong

Cosine similarity only depends on direction, so a vector's length shouldn't
matter. Qdrant scales cosine vectors to length 1 when it stores them, but skips
vectors shorter than about 0.000345. Their scores come out close to 0, so exact
search ranks them too low. Queries that short have the same problem.

## See it

    docker compose up -d --wait
    .venv/bin/python findings/0001_short_cosine.py

Both vectors are compared with `[1, 0]`. The first one points the same way, so it
should score 1 and come first:

    [1, 1] scored 0.7071
    [0.0001, 0] scored 0.0001

pgvector 1.0.0 gives 1 and 0.7071 for the same vectors.

## How it was found

`sweep.py` reported seed 3, which uses very short vectors with cosine distance.
`shrink.py 3` cut it from 1,000 points to one point with one number.

Until it's fixed, `sweep.py`, `churn.py` and `approx.py` repeat a failed cosine
check with this bug built into the right answer. If everything then matches, the
seed is shown as a known bug. If not, it counts as a new mismatch.
