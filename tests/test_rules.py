"""Plant wrong answers and make sure the rules notice. No database needed."""

import pytest

from brute_force import brute_force
from compare import broken_rules, find_problems
from data import make_data

VECTORS, COLORS, QUERY = make_data(0)
EVERYTHING = brute_force(VECTORS, COLORS, QUERY, "red", len(VECTORS))
GOOD = EVERYTHING[:10]
BLUE = COLORS.index("blue")

ALWAYS_WRONG = {
    "duplicate ids": GOOD[:9] + [GOOD[8]],
    "limit was": EVERYTHING[:11],
    "does not match the filter": GOOD[:9] + [(BLUE, GOOD[9][1])],
    "real score": [(GOOD[0][0], GOOD[0][1] + 0.01)] + GOOD[1:],
    "scores higher than": GOOD[::-1],
}


def exact(answer):
    return find_problems(answer, VECTORS, COLORS, QUERY, "red", 10)


def approximate(answer):
    return broken_rules(answer, dict(EVERYTHING), 10)


@pytest.mark.parametrize("check", [exact, approximate])
def test_right_answer_passes(check):
    assert check(GOOD) == []


@pytest.mark.parametrize("check", [exact, approximate])
@pytest.mark.parametrize("message", ALWAYS_WRONG)
def test_wrong_answer_is_caught(check, message):
    problems = check(ALWAYS_WRONG[message])
    assert any(message in problem for problem in problems)


def test_missed_result_is_only_wrong_in_exact_search():
    missed = GOOD[:4] + EVERYTHING[5:11]
    assert exact(missed)
    assert approximate(missed) == []


def test_rounding_is_not_a_problem():
    rounded = [(i, score * (1 + 1e-7)) for i, score in GOOD]
    assert exact(rounded) == []


def test_ties_may_swap():
    vectors = VECTORS.copy()
    first, second = GOOD[0][0], GOOD[1][0]
    vectors[second] = vectors[first]
    tied = brute_force(vectors, COLORS, QUERY, "red", 10)
    swapped = [tied[1], tied[0]] + tied[2:]
    assert find_problems(swapped, vectors, COLORS, QUERY, "red", 10) == []


def test_no_filter_searches_every_color_but_not_deleted_points():
    best = brute_force(VECTORS, COLORS, QUERY, None, 1)[0][0]
    colors = list(COLORS)
    colors[best] = None
    ids = [i for i, _ in brute_force(VECTORS, colors, QUERY, None, len(VECTORS))]
    assert len(ids) == len(VECTORS) - 1
    assert best not in ids
