"""Tests of the number helpers (ashdisperse.utilities)."""
import pytest

from ashdisperse.utilities import nice_round_down, nice_round_up


@pytest.mark.parametrize("val, up, down", [
    (3.2, 4.0, 3.0),
    (47.0, 50.0, 40.0),
    (120.0, 200.0, 100.0),
    (1.0, 1.0, 1.0),
    (0.95, 1.0, 0.9),
    # below 1: one significant figure, as above (int(log10) rounded these
    # by a whole decade: 0.032 up to 0.1 and down to 0)
    (0.032, 0.04, 0.03),
    (0.0047, 0.005, 0.004),
])
def test_nice_rounding_keeps_one_significant_figure(val, up, down):
    assert nice_round_up(val) == pytest.approx(up)
    assert nice_round_down(val) == pytest.approx(down)


def test_nice_rounding_with_a_given_magnitude():
    assert nice_round_up(7.3, 1) == 8
    assert nice_round_down(7.3, 1) == 7
