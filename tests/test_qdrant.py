"""Lose real changes on their way to Qdrant and make sure the checks notice."""

import pytest
from qdrant_client import QdrantClient

import approx
import churn
from changes import apply_to_qdrant


@pytest.fixture(scope="module")
def client():
    return QdrantClient(url="http://localhost:6333")


def lose(kind):
    def apply(client, change):
        if change[0] != kind:
            apply_to_qdrant(client, change)

    return apply


def test_nothing_lost(client):
    assert churn.check_seed(client, 0) == []
    assert approx.check_seed(client, 0)[0] == []


@pytest.mark.parametrize("kind", ["delete", "recolor", "replace"])
def test_churn_notices_lost_changes(client, monkeypatch, kind):
    monkeypatch.setattr(churn, "apply_to_qdrant", lose(kind))
    assert churn.check_seed(client, 0)


@pytest.mark.parametrize("kind", ["delete", "recolor", "replace"])
def test_approx_notices_lost_changes(client, monkeypatch, kind):
    monkeypatch.setattr(approx, "apply_to_qdrant", lose(kind))
    assert approx.check_seed(client, 0)[0]
