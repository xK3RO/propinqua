"""Shrink a planted bug. No database needed."""

from brute_force import brute_force
from data import make_data
from shrink import Search, problems_in, shrink


class BrokenDB:
    """Correct, except that any point starting with a number above 2 gets a wrong score."""

    def load(self, vectors, fields, distance):
        self.data = vectors, fields, distance

    def search(self, query, where, limit, offset):
        vectors, fields, distance = self.data
        answers = brute_force(vectors, fields, query, where, distance)
        return [
            (answer.id, answer.score + (1 if vectors[answer.id][0] > 2 else 0))
            for answer in answers[offset : offset + limit]
        ]


def test_shrinks_to_one_point():
    vectors, fields, query = make_data(0)
    search = Search(vectors, fields, query, ("not", ["red"]), 100, 10, "euclid")
    assert problems_in(BrokenDB(), search)
    small = shrink(BrokenDB(), search)
    assert problems_in(BrokenDB(), small)
    assert small.vectors.shape == (1, 1)
    assert small.where is None
    assert small.limit == 1
    assert small.offset == 0
