import numpy as np
import pytest

from data import SHAPES, make_data
from whole import as_bytes


@pytest.mark.parametrize("shape", SHAPES)
def test_every_number_fits_in_a_byte(shape):
    vectors, _, _ = make_data(3, shape)
    rows = as_bytes(vectors, shape, np.abs(vectors).max())
    assert (rows == rows.astype(np.uint8)).all()
    assert rows.any(axis=1).all()
    assert rows.max() == 255


def test_bigger_numbers_than_the_data_are_cut_off():
    assert as_bytes(np.array([-4.0, 1.0]), "plain", 2).tolist() == [[255, 128]]
