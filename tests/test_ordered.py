from ordered import compare_orders, expected_order


def test_ties_can_come_in_any_order():
    assert compare_orders([(3, 5), (1, 5), (2, 9)], [(1, 5), (3, 5), (2, 9)]) == []


def test_wrong_orders_are_caught():
    right = [(1, 5), (3, 5), (2, 9)]
    assert "place 2" in compare_orders([(1, 5), (2, 9), (3, 5)], right)[0]
    assert "read 2 points" in compare_orders(right[:2], right)[0]
    # the right values, but one id came twice and another never did
    assert compare_orders([(1, 5), (1, 5), (2, 9)], right) == ["ids with 5: [1, 1], expected [1, 3]"]


def test_points_without_the_field_are_left_out():
    fields = [{"price": 4}, {"price": None}, None, {"price": 7}]
    assert expected_order(fields, None, "price", True) == [(3, 7), (0, 4)]
