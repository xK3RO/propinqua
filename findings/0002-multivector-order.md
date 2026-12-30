# Euclidean search over several vectors per point can put the wrong point first

**Database:** Qdrant 1.21.0, checked December 29, 2026
**Status:** the score is a known difference that Qdrant decided not to change, see
[qdrant#6294](https://github.com/qdrant/qdrant/issues/6294). The reason given is that
the ranking stays right. The example below shows that it doesn't. A search of Qdrant's
issues on December 29, 2026 found nobody who had pointed that out, but one could have
been missed.

## What goes wrong

A point can have several vectors, and so can a search. Qdrant's MaxSim takes each vector
in the search, finds the closest one in the point, and adds those distances up. With
Euclidean distance, Qdrant adds up the squared distances instead, and takes one square
root at the end.

A comment in [its code](https://github.com/qdrant/qdrant/blob/v1.21.0/lib/segment/src/vector_storage/query_scorer/mod.rs#L79-L81)
says that "the score value will be different but the ranking will be the same". That
holds when the search has one vector. With two or more it can fail, because squaring
makes one big distance count for more than several small ones.

## See it

    docker compose up -d --wait
    .venv/bin/python findings/0002_multivector_order.py

Point 1 is 3 away from both vectors in the search, so its distances add up to 6. Point 2
is 0 and 5 away, which adds up to 5, so it should come first:

    place 1: point 1, score 4.2426, distances add up to 6
    place 2: point 2, score 5.0000, distances add up to 5

4.2426 is the square root of 3² + 3², and 5 is the square root of 0² + 5².

Dot product, cosine and Manhattan add up the plain scores, and matched in every seed.

## How often

In 1,000 made-up searches (3 vectors each, over 1,000 points with 3 vectors of 16 random
numbers), the two ways of adding up disagreed on the best point 162 times. That was
worked out with numpy, not measured in Qdrant. Real data can be very different.

## How it was found

`multi.py` reported seed 6, the first one with Euclidean distance. It now expects
Qdrant's way of adding up, so that it can still find other problems.
