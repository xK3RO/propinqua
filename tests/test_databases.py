"""Lose real changes on their way to the database and make sure the checks notice."""

import pytest

import approx
import churn
from databases import DATABASES

KINDS = ["delete", "recolor", "replace"]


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


@pytest.mark.parametrize("kind", KINDS)
def test_churn_notices_lost_changes(db, monkeypatch, kind):
    monkeypatch.setattr(db, "apply", lose(db, kind))
    assert churn.check_seed(db, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_approx_notices_lost_changes(db, monkeypatch, kind):
    monkeypatch.setattr(db, "apply", lose(db, kind))
    assert approx.check_seed(db, 0)[0]
