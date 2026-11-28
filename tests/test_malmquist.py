import numpy as np
import pytest

from peerfrontier.data import matrices
from peerfrontier.malmquist import malmquist


@pytest.fixture(scope="module")
def result(frame24, frame25):
    X0, Y0 = matrices(frame24)
    X1, Y1 = matrices(frame25)
    return malmquist(X0, Y0, X1, Y1)


def test_index_equals_catch_up_times_frontier_shift(result):
    np.testing.assert_allclose(
        result.index, result.efficiency_change * result.technical_change, atol=1e-9
    )
    geometric = np.sqrt(result.theta_10 / result.theta_00 * result.theta_11 / result.theta_01)
    np.testing.assert_allclose(result.index, geometric, atol=1e-9)


def test_median_frontier_shift_recovers_digital_adoption(result):
    assert abs(np.median(result.technical_change) - 1 / 0.95) < 0.02


def test_planted_decliners_show_catch_up_below_point_nine(network, frame25, result):
    ids = list(frame25.index)
    for b in network[2]["planted"]["declining"]:
        assert result.efficiency_change[ids.index(b)] < 0.9
    steady = [i for i, b in enumerate(ids) if b not in network[2]["planted"]["declining"]]
    assert np.median(result.efficiency_change[steady]) == pytest.approx(1.0, abs=0.01)


def test_identical_data_under_an_unchanged_frontier_gives_index_one(xy25):
    X, Y = xy25
    res = malmquist(X, Y, X, Y)
    np.testing.assert_allclose(res.index, 1.0, atol=1e-9)
    np.testing.assert_allclose(res.efficiency_change, 1.0, atol=1e-9)
    np.testing.assert_allclose(res.technical_change, 1.0, atol=1e-9)


def test_uniform_input_saving_is_pure_frontier_shift(xy25):
    X, Y = xy25
    res = malmquist(X, Y, 0.9 * X, Y)
    np.testing.assert_allclose(res.efficiency_change, 1.0, atol=1e-8)
    np.testing.assert_allclose(res.technical_change, 1 / 0.9, atol=1e-8)
    np.testing.assert_allclose(res.index, 1 / 0.9, atol=1e-8)


def test_one_branch_getting_worse_is_pure_catch_up_loss():
    X0 = np.array([[2.0], [4.0], [5.0], [3.0]])
    Y0 = np.array([[2.0], [3.0], [5.0], [1.5]])
    X1 = X0.copy()
    X1[1] = 5.0  # inefficient branch 1 needs more input; the frontier (branches 0, 2) is unchanged
    res = malmquist(X0, Y0, X1, Y0)
    assert res.efficiency_change[1] == pytest.approx(0.6 / 0.75)
    assert res.technical_change[1] == pytest.approx(1.0)
    np.testing.assert_allclose(res.index[[0, 2, 3]], 1.0, atol=1e-9)


def test_shape_mismatch_is_rejected(xy25):
    X, Y = xy25
    with pytest.raises(ValueError):
        malmquist(X, Y, X[:-1], Y[:-1])
