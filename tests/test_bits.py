import numpy as np
import pytest

import bits
import brute_force


def score(distance, first, second):
    scores, _ = brute_force.BIT_DISTANCES[distance](np.array([first], float), np.array(second, float))
    return scores[0]


def test_distances_between_bits():
    assert score("hamming", [1, 0, 1, 1], [1, 1, 0, 1]) == -2
    assert score("jaccard", [1, 0, 1, 1], [1, 1, 0, 1]) == pytest.approx(-0.5)
    assert score("jaccard", [1, 1, 0, 0], [0, 0, 1, 1]) == -1
    # pgvector says two empty vectors are as different as can be
    assert score("jaccard", [0, 0], [0, 0]) == -1


def test_a_wrong_formula_is_noticed(monkeypatch):
    from pgvector_db import PgvectorDB

    def one_bit_missed(vectors, query):
        return brute_force.hamming(vectors[:, :-1], query[:-1])

    db = PgvectorDB()
    seed = next(s for s in range(50) if bits.make_bit_case(s).distance == "hamming")
    assert bits.check_seed(db, seed) == []
    monkeypatch.setitem(brute_force.BIT_DISTANCES, "hamming", one_bit_missed)
    assert bits.check_seed(db, seed)
