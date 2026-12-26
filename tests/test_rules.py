"""Plant wrong answers and make sure the rules notice. No database needed."""

import math
from datetime import timedelta, timezone

import numpy as np
import pytest

from brute_force import DISTANCES, brute_force, matches
from cases import FILTERS, make_case
from compare import broken_rules, find_problems
from data import NEW_YEAR, SHAPES, make_data
from databases import known_bug

VECTORS, FIELDS, QUERY = make_data(0)
TRUTH = brute_force(VECTORS, FIELDS, QUERY, ("is", ["red"]), "dot")
EVERYTHING = [(answer.id, answer.score) for answer in TRUTH]
GOOD = EVERYTHING[:10]
BLUE = next(i for i, point in enumerate(FIELDS) if point["color"] == "blue")

ALWAYS_WRONG = {
    "duplicate ids": GOOD[:9] + [GOOD[8]],
    "limit was": EVERYTHING[:11],
    "does not match the filter": GOOD[:9] + [(BLUE, GOOD[9][1])],
    "real score": [(GOOD[0][0], GOOD[0][1] + 0.01)] + GOOD[1:],
    "score nan": [(GOOD[0][0], math.nan)] + GOOD[1:],
    "scores higher than": GOOD[::-1],
}


def exact(answer):
    return find_problems(answer, TRUTH, 10)


def approximate(answer):
    return broken_rules(answer, TRUTH, 10)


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


def test_offset_skips_the_best_results():
    assert find_problems(EVERYTHING[5:15], TRUTH, 10, offset=5) == []
    assert find_problems(EVERYTHING[4:14], TRUTH, 10, offset=5)
    assert find_problems([], TRUTH, 10, offset=len(TRUTH)) == []


def test_rounding_is_not_a_problem():
    rounded = [(i, score * (1 + 1e-7)) for i, score in GOOD]
    assert exact(rounded) == []


def test_ties_may_swap():
    vectors = VECTORS.copy()
    first, second = GOOD[0][0], GOOD[1][0]
    vectors[second] = vectors[first]
    truth = brute_force(vectors, FIELDS, QUERY, ("is", ["red"]), "dot")
    tied = [(answer.id, answer.score) for answer in truth[:10]]
    swapped = [tied[1], tied[0]] + tied[2:]
    assert find_problems(swapped, truth, 10) == []


def test_filters_and_deleted_points():
    fields = [{"color": "red"}, {"color": "green"}, {"color": "blue"}, None]
    vectors = np.eye(4, dtype=np.float32)
    wanted = {
        None: {0, 1, 2},
        ("is", "red"): {0},
        ("any", "red", "blue"): {0, 2},
        ("not", "red"): {1, 2},
        ("not", "red", "blue"): {1},
    }
    for where, ids in wanted.items():
        where = where and (where[0], list(where[1:]))
        assert where in FILTERS
        assert {a.id for a in brute_force(vectors, fields, vectors[0], where, "dot")} == ids


def test_tag_filters():
    fields = [{"tags": tags} for tags in ([], ["sale"], ["rare", "new"], ["new", "sale", "rare"])]
    wanted = [
        (("tagged", ["sale"]), {1, 3}),
        (("tagged", ["new", "rare"]), {2, 3}),
        (("tagged", ["old"]), set()),
        (("untagged", ["sale"]), {0, 2}),
        (("untagged", ["new", "sale", "rare"]), {0}),
        (("all", [("tagged", ["new"]), ("tagged", ["rare"]), ("untagged", ["sale"])]), {2}),
    ]
    for where, ids in wanted:
        assert where in FILTERS
        assert {i for i, point in enumerate(fields) if matches(point, where)} == ids


def test_time_filters():
    hour, tick = timedelta(hours=1), timedelta(microseconds=1)
    abroad = NEW_YEAR.astimezone(timezone(5.5 * hour))
    times = [NEW_YEAR, NEW_YEAR - tick, NEW_YEAR + tick, abroad, None]
    fields = [{"added": time} for time in times]
    wanted = [
        ({"gte": NEW_YEAR}, {0, 2, 3}),
        ({"gt": NEW_YEAR}, {2}),
        ({"lt": abroad}, {1}),
        ({"gt": NEW_YEAR - hour, "lte": NEW_YEAR}, {0, 1, 3}),
    ]
    for where, ids in wanted:
        assert {i for i, point in enumerate(fields) if matches(point, ("added", where))} == ids


def test_price_and_combined_filters():
    points = [("red", 0), ("red", 10), ("blue", 7), ("green", None), ("green", 20)]
    fields = [{"color": color, "price": price} for color, price in points]
    wanted = [
        (("price", {"gte": 0, "lt": 10}), {0, 2}),
        (("price", {"gt": 0, "lte": 10}), {1, 2}),
        (("price", {"gt": 7, "lt": 8}), set()),
        (("all", [("is", ["red"]), ("price", {"gte": 10})]), {1}),
        (("either", [("not", ["red", "blue"]), ("price", {"gt": 19})]), {3, 4}),
    ]
    for where, ids in wanted:
        assert where in FILTERS
        assert {i for i, point in enumerate(fields) if matches(point, where)} == ids


def test_distances_by_hand():
    vectors = np.array([[3, 4]], dtype=np.float32)
    query = np.array([0, 4], dtype=np.float32)
    scores = {name: brute_force(vectors, ["red"], query, None, name)[0].score for name in DISTANCES}
    assert scores == {"dot": 16, "cosine": 0.8, "euclid": -3, "manhattan": -3}


def test_known_bug_only_explains_short_vectors():
    query = np.array([1, 0], dtype=np.float32)
    short = brute_force(np.array([[1e-4, 0]], dtype=np.float32), [{}], query, None, "short_cosine")
    assert short[0].score == pytest.approx(1e-4)
    for name in ("cosine", "short_cosine"):
        longer = brute_force(np.array([[1e-3, 0]], dtype=np.float32), [{}], query, None, name)
        assert longer[0].score == pytest.approx(1)


def test_other_problems_are_not_called_known():
    class DB:
        known_bugs = {"cosine": ("link", "short_cosine")}

    case = make_case(0)._replace(distance="cosine")
    assert known_bug(DB, case, lambda formula: []) == "link"
    assert known_bug(DB, case, lambda formula: ["still wrong"]) == ""
    assert known_bug(DB, case._replace(distance="dot"), lambda formula: []) == ""


@pytest.mark.parametrize("shape", SHAPES)
def test_data_is_repeatable_and_usable(shape):
    vectors, _, query = make_data(5, shape)
    assert np.array_equal(vectors, make_data(5, shape)[0])
    assert np.isfinite(vectors).all()
    assert vectors.any(axis=1).all() and query.any()


def test_cases_cover_everything():
    cases = [make_case(seed) for seed in range(100)]
    assert {case.shape for case in cases} == set(SHAPES)
    assert {case.distance for case in cases} == set(DISTANCES)
