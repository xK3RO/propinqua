import operator
from typing import NamedTuple

import numpy as np

# Databases work in 32-bit floats, so their scores can be off by about this much.
ROUNDING = 1e-5

COMPARE = {"gt": operator.gt, "gte": operator.ge, "lt": operator.lt, "lte": operator.le}


class Answer(NamedTuple):
    id: int
    score: float
    slack: float  # how far off a correct 32-bit score can be


def dot(vectors, query):
    products = vectors * query
    return products.sum(axis=1), np.abs(products).sum(axis=1) * ROUNDING


def cosine(vectors, query):
    lengths = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    return (vectors * query).sum(axis=1) / lengths, np.full(len(vectors), ROUNDING)


def short_cosine(vectors, query):
    """Cosine with the bug in findings/0001: very short vectors are not scaled to length 1."""
    scaled = [scale_unless_short(row) for row in [*vectors, query]]
    return np.array(scaled[:-1]) @ scaled[-1], np.full(len(vectors), ROUNDING)


def scale_unless_short(row):
    squares = row @ row
    return row if squares < np.finfo(np.float32).eps else row / np.sqrt(squares)


def euclid(vectors, query):
    distances = np.linalg.norm(vectors - query, axis=1)
    return -distances, distances * ROUNDING


def manhattan(vectors, query):
    distances = np.abs(vectors - query).sum(axis=1)
    return -distances, distances * ROUNDING


def hamming(vectors, query):
    """How many bits differ."""
    return -np.abs(vectors - query).sum(axis=1), np.zeros(len(vectors))


def jaccard(vectors, query):
    """The share of bits set in either one that isn't set in both. 1 if nothing is shared."""
    both = np.minimum(vectors, query).sum(axis=1)
    either = np.maximum(vectors, query).sum(axis=1)
    return both / np.maximum(either, 1) - 1, np.full(len(vectors), ROUNDING)


# Each returns (scores, slacks). A higher score is always better, so distances are negative.
DISTANCES = {"dot": dot, "cosine": cosine, "euclid": euclid, "manhattan": manhattan}
# Only for vectors of zeros and ones
BIT_DISTANCES = {"hamming": hamming, "jaccard": jaccard}
# Wrong formulas that explain reported bugs. No case asks for these.
BUGGY = {"short_cosine": short_cosine}


def matches(fields, where):
    """Decide if a point passes the filter. Fields of None mean it was deleted."""
    if fields is None:
        return False
    if where is None:
        return True
    kind, wanted = where
    if kind == "all":
        return all(matches(fields, part) for part in wanted)
    if kind == "either":
        return any(matches(fields, part) for part in wanted)
    if kind == "tagged":
        return any(tag in wanted for tag in fields["tags"])
    if kind == "untagged":
        return not any(tag in wanted for tag in fields["tags"])
    if kind in ("price", "added"):
        value = fields[kind]
        # a point without a price or a time is never in a range
        return value is not None and all(COMPARE[op](value, wanted[op]) for op in wanted)
    return fields["color"] not in wanted if kind == "not" else fields["color"] in wanted


def brute_force(vectors, fields, query, where, distance):
    """Return every matching point as an Answer, best first."""
    # 64-bit floats, so this side is more accurate than the database
    scores, slacks = (DISTANCES | BIT_DISTANCES | BUGGY)[distance](vectors.astype(float), query.astype(float))
    answers = [
        Answer(i, float(scores[i]), float(slacks[i]))
        for i in range(len(vectors))
        if matches(fields[i], where)
    ]
    return sorted(answers, key=lambda answer: -answer.score)
