import numpy as np
import pytest

from multi import right_answer

POINTS = [np.array([[3, 0], [103, 0]]), np.array([[0, 0], [105, 0]])]
QUERY = np.array([[0, 0], [100, 0]])


def ranked(distance):
    return [(answer.id, answer.score) for answer in right_answer(POINTS, [{}, {}], QUERY, None, distance)]


def test_best_scores_are_added_up():
    # 0 + 5 beats 3 + 3
    assert ranked("manhattan") == [(1, -5), (0, -6)]
    # every vector in the search picks the point's longest one
    assert ranked("dot") == [(1, 10500), (0, 10300)]


def test_euclid_adds_up_squares_like_qdrant():
    # the root of 9 + 9 beats the root of 0 + 25, see findings/0002
    assert ranked("euclid") == [(0, pytest.approx(-(18**0.5))), (1, -5)]
