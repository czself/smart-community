"""5-minute budget: what to skip so the rest (always including lights and parking) fits."""
import math

import pytest

from sc_finals.budget import Budget, Step, travel_s


def test_travel_s():
    assert travel_s((0, 0, 0), (3, 4, 0), 0.2, 1.2) == pytest.approx(30.0)
    assert travel_s((0, 0, 0), (3, 4, math.pi), 0.2, 1.2, turn_rad_s=0.5) == pytest.approx(30.0 + 2 * math.pi)
    assert travel_s((1, 1, 3.0), (1, 1, -3.0), 0.2) == pytest.approx((2 * math.pi - 6.0) / 0.5)   # wrapped
    assert travel_s((0, 0, 0), (0, 0, 0), 0.3) == 0.0
    for bad in [dict(speed_mps=0), dict(speed_mps=-1), dict(speed_mps=0.2, turn_rad_s=0),
                dict(speed_mps=0.2, path_factor=0)]:
        with pytest.raises(ValueError):
            travel_s((0, 0, 0), (1, 0, 0), **bad)


def test_budget_basics():
    b = Budget(300, 15)
    assert b.deadline == 285
    assert b.left(200) == 85
    assert not b.over(284.9) and b.over(285) and b.over(400)
    assert Budget().deadline == 285
    for bad in [(0, 0), (-5, 0), (300, -1), (300, 300), (300, 301)]:
        with pytest.raises(ValueError):
            Budget(*bad)


def steps():
    return [Step('A', 10, 8, 12), Step('L', 5, 13, required=True), Step('B', 10, 6, 4),
            Step('C', 10, 10, 10), Step('P', 10, 15, required=True)]


def test_need():
    b = Budget(300, 15)
    assert b.need(steps()) == 97
    assert b.need(steps(), skip=['B', 'C']) == 81
    assert b.need([]) == 0


def test_plan_fits_nothing_skipped():
    assert Budget(300, 15).plan(100, steps()) == []          # left 185 >= 97
    assert Budget(300, 15).plan(188, steps()) == []          # left exactly 97


def test_plan_skips_lowest_value_per_second_first():
    b = Budget(300, 15)
    assert b.plan(194, steps()) == ['B']                     # left 91: skipping B (0.67 pt/s) is enough
    assert b.plan(200, steps()) == ['B', 'C']                # left 85: then C (1.0 pt/s); A (1.5) kept
    assert b.plan(212, steps()) == ['A', 'B', 'C']           # left 73: needs all three (73 >= 73)


def test_plan_cannot_fit_skips_all_optional():
    b = Budget(300, 15)
    assert b.plan(240, steps()) == ['A', 'B', 'C']           # even 73 s does not fit into 45 s
    assert b.plan(400, steps()) == ['A', 'B', 'C']           # already over the deadline


def test_plan_ties_skip_later_first_and_zero_work_never_skipped():
    b = Budget(100, 0)
    s = [Step('X', 10, 4, 4), Step('V', 10, 0, 0), Step('Y', 10, 4, 4), Step('Z', 10, 10, 30)]
    assert b.plan(46, s) == ['Y']                            # need 58, left 54: X and Y tie, later goes first
    assert b.plan(50, s) == ['X', 'Y']
    assert 'V' not in b.plan(99, s)                          # skipping a 0 s via saves nothing


def test_plan_never_skips_required_and_keeps_order():
    b = Budget(300, 0)
    s = [Step('L1', 5, 13, required=True), Step('S2', 5, 5, 1), Step('S1', 5, 5, 2), Step('P', 5, 15, required=True)]
    assert b.plan(300, s) == ['S2', 'S1']                    # step order, not skip order
    assert b.plan(300, [Step('P', 5, 15, required=True)]) == []


def test_bad_steps():
    b = Budget(300, 15)
    for bad in [[Step('A', -1, 1, 1)], [Step('A', 1, -1, 1)], [Step('A', 1, 1, -1)],
                [Step('A', 1, 1, 1), Step('A', 2, 2, 2)]]:
        with pytest.raises(ValueError):
            b.plan(0, bad)
        with pytest.raises(ValueError):
            b.need(bad)
