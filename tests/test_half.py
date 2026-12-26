import numpy as np

from half import COSINE_SLACK, make_half_case, right_answer


def test_numbers_are_rounded_to_half_size():
    vectors = np.array([[1.0001], [2]], dtype=np.float32)
    fields = [{}, {}]
    query = np.array([1], dtype=np.float32)
    # half-size floats near 1 are about 0.001 apart, so 1.0001 becomes 1
    answers = right_answer(vectors, fields, query, None, "dot")
    assert [(answer.id, answer.score) for answer in answers] == [(1, 2.0), (0, 1.0)]


def test_scaling_first_stays_inside_the_cosine_slack():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(500, 7)).astype(np.float32)
    units = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    halves = units.astype(np.float16).astype(float)
    truth = right_answer(rows[1:], [{}] * 499, rows[0], None, "cosine")
    for answer in truth:
        assert abs(halves[answer.id + 1] @ halves[0] - answer.score) <= COSINE_SLACK


def test_cases_fit_in_half_size():
    assert all(make_half_case(seed).shape not in ("huge", "tiny") for seed in range(50))
