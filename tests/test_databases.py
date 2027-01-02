"""Lose real changes on their way to the database and make sure the checks notice."""

import pytest

import approx
import batch
import churn
import multi
import ordered
import pages
import sparse
import whole
import within
from databases import DATABASES

KINDS = ["delete", "edit", "replace"]


@pytest.fixture(scope="module", params=DATABASES)
def db(request):
    return DATABASES[request.param]()


def lose(db, kind):
    real_apply = db.apply

    def apply(change):
        if change[0] != kind:
            real_apply(change)

    return apply


def test_nothing_lost(db):
    assert churn.check_seed(db, 0) == []
    assert approx.check_seed(db, 0)[0] == []


def test_within_notices_an_ignored_limit(db, monkeypatch):
    assert within.check_seed(db, 0) == []
    real_search = db.search
    monkeypatch.setattr(db, "search", lambda *args, worst, **options: real_search(*args, **options))
    assert within.check_seed(db, 0)


def test_batch_notices_swapped_answers(db, monkeypatch):
    assert batch.check_seed(db, 0) == []
    real_search = db.search_batch
    monkeypatch.setattr(db, "search_batch", lambda searches: real_search(searches)[::-1])
    assert batch.check_seed(db, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_churn_notices_lost_changes(db, monkeypatch, kind):
    monkeypatch.setattr(db, "apply", lose(db, kind))
    assert churn.check_seed(db, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_approx_notices_lost_changes(db, monkeypatch, kind):
    monkeypatch.setattr(db, "apply", lose(db, kind))
    assert approx.check_seed(db, 0)[0]


@pytest.mark.parametrize("kind", KINDS)
def test_half_size_approx_notices_lost_changes(db, monkeypatch, kind):
    assert approx.check_seed(db, 0, "half")[0] == []
    monkeypatch.setattr(db, "apply", lose(db, kind))
    assert approx.check_seed(db, 0, "half")[0]


def test_sparse_notices_lost_changes(db, monkeypatch):
    assert sparse.check_seed(db, 0) == []
    monkeypatch.setattr(db, "apply", lose(db, "replace"))
    assert sparse.check_seed(db, 0)


def test_pages_notice_a_skipped_point(db, monkeypatch):
    assert pages.check_seed(db, 1) == []
    real_page = db.read_page

    def skip_one(where, size, after=None):
        # like a database that starts the next page one point too late
        return real_page(where, size, None if after is None else after + 1)

    monkeypatch.setattr(db, "read_page", skip_one)
    assert pages.check_seed(db, 1)


def test_sorted_pages_notice_a_lost_tie():
    db = DATABASES["qdrant"]()
    assert ordered.check_seed(db, 1) == []
    real_page = db.read_sorted

    def drop_ties(where, field, descending, size, start=None, skip=()):
        # like a database that starts the next page after the last value, not at it
        page = real_page(where, field, descending, 1000, start, skip)
        return [pair for pair in page if pair[1] != start][:size]

    db.read_sorted = drop_ties
    assert ordered.check_seed(db, 1)


def test_bytes_notice_one_wrong_number():
    db = DATABASES["qdrant"]()
    assert whole.check_seed(db, 0) == []
    real_load = db.load

    def load(vectors, *rest, **options):
        vectors = vectors.copy()
        vectors[0, 0] += 1 if vectors[0, 0] < whole.BIGGEST else -1
        real_load(vectors, *rest, **options)

    db.load = load
    assert whole.check_seed(db, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_multi_notices_lost_changes(kind):
    db = DATABASES["qdrant"]()
    assert multi.check_seed(db, 0) == []
    db.apply = lose(db, kind)
    assert multi.check_seed(db, 0)
