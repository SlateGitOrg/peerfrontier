import numpy as np
import pytest

from peerfrontier.dea import (
    CRS,
    NIRS,
    VRS,
    dea,
    evaluate,
    returns_to_scale,
    scores,
    super_efficiency,
)

X1 = np.array([2.0, 4.0, 5.0, 3.0])
Y1 = np.array([2.0, 3.0, 5.0, 1.5])

X2 = np.array([[2, 4], [4, 2], [4, 4], [3, 5], [2, 6]], dtype=float)
Y2 = np.ones((5, 1))


def test_one_input_one_output_crs_scores():
    res = dea(X1, Y1, CRS)
    np.testing.assert_allclose(res.theta, [1.0, 0.75, 1.0, 0.5], atol=1e-9)


def test_one_input_one_output_vrs_scores():
    res = dea(X1, Y1, VRS)
    np.testing.assert_allclose(res.theta, [1.0, 0.75, 1.0, 2.0 / 3.0], atol=1e-9)


def test_scale_efficiency_of_fourth_unit():
    crs = dea(X1, Y1, CRS).theta
    vrs = dea(X1, Y1, VRS).theta
    assert crs[3] / vrs[3] == pytest.approx(0.75, abs=1e-9)


def test_two_input_fixture_scores_and_slack():
    res = dea(X2, Y2, CRS)
    np.testing.assert_allclose(res.theta, [1, 1, 0.75, 0.75, 1], atol=1e-9)
    # (2, 6) is on the frontier but wastes 2 units of the second input against (2, 4).
    np.testing.assert_allclose(res.input_slack[4], [0.0, 2.0], atol=1e-7)
    np.testing.assert_allclose(res.input_target[4], [2.0, 4.0], atol=1e-7)
    assert np.all(res.input_slack[[0, 1, 2]] == 0.0)


def test_phase_two_reports_peers_and_targets():
    res = dea(X2, Y2, CRS)
    # (4, 4) is dominated by the midpoint (3, 3) of (2, 4) and (4, 2): theta 0.75.
    np.testing.assert_allclose(res.lam[2], [0.5, 0.5, 0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(res.input_target[2], [3.0, 3.0], atol=1e-9)


def test_output_slack_is_reported():
    # Same input, but unit 1 produces strictly less of output 2 than unit 0.
    X = np.array([[1.0], [1.0]])
    Y = np.array([[2.0, 5.0], [2.0, 3.0]])
    res = dea(X, Y, VRS)
    assert res.theta[1] == pytest.approx(1.0)
    np.testing.assert_allclose(res.output_slack[1], [0.0, 2.0], atol=1e-7)
    np.testing.assert_allclose(res.output_target[1], [2.0, 5.0], atol=1e-7)


def test_vrs_never_below_crs(xy25):
    X, Y = xy25
    crs, vrs = scores(X, Y, X, Y, CRS), scores(X, Y, X, Y, VRS)
    assert np.all(vrs >= crs - 1e-9)


def test_crs_is_invariant_to_scaling_a_branch(xy25):
    X, Y = xy25
    base = scores(X, Y, X, Y, CRS)
    X2_, Y2_ = X.copy(), Y.copy()
    X2_[7] *= 3
    Y2_[7] *= 3
    after = scores(X2_, Y2_, X2_, Y2_, CRS)
    assert after[7] == pytest.approx(base[7], abs=1e-8)


def test_doubling_only_inputs_halves_the_crs_score(xy25):
    X, Y = xy25
    base = scores(X, Y, X, Y, CRS)
    i = int(np.argmin(np.abs(base - 0.8)))  # an inefficient branch: nobody's peer
    assert base[i] < 0.95
    X2_ = X.copy()
    X2_[i] *= 2
    after = scores(X2_, Y, X2_, Y, CRS)
    assert after[i] == pytest.approx(base[i] / 2, abs=1e-8)
    others = np.arange(len(base)) != i
    np.testing.assert_allclose(after[others], base[others], atol=1e-9)


def test_a_dominated_branch_changes_no_other_score(xy25):
    X, Y = xy25
    base = scores(X, Y, X, Y, CRS)
    base_vrs = scores(X, Y, X, Y, VRS)
    # Twice the inputs of branch 0 for the same outputs, and fewer outputs for branch 0's inputs.
    Xd = np.vstack([X, 2.0 * X[0]])
    Yd = np.vstack([Y, Y[0]])
    after = scores(Xd, Yd, Xd, Yd, CRS)
    after_vrs = scores(Xd, Yd, Xd, Yd, VRS)
    np.testing.assert_allclose(after[:-1], base, atol=1e-9)
    np.testing.assert_allclose(after_vrs[:-1], base_vrs, atol=1e-9)
    assert after[-1] <= 0.5 + 1e-9


@pytest.mark.parametrize("rts", [CRS, VRS])
def test_projections_rescore_as_efficient_with_zero_slacks(xy25, rts):
    X, Y = xy25
    res = dea(X, Y, rts)
    again = evaluate(res.input_target, res.output_target, X, Y, rts)
    np.testing.assert_allclose(again.theta, 1.0, atol=1e-6)
    assert np.all(again.input_slack == 0.0)
    assert np.all(again.output_slack == 0.0)


def test_slack_phase_does_not_change_theta(xy25):
    X, Y = xy25
    with_slacks = dea(X, Y, CRS, slacks=True)
    without = dea(X, Y, CRS, slacks=False)
    np.testing.assert_allclose(with_slacks.theta, without.theta, atol=1e-12)


def test_super_efficiency_frontier_branches_exceed_one(xy25):
    X, Y = xy25
    ordinary = scores(X, Y, X, Y, CRS)
    sup = super_efficiency(X, Y, CRS)
    frontier = ordinary > 1 - 1e-7
    assert frontier.sum() >= 8
    assert np.all(sup.theta[frontier] >= 1 - 1e-7)
    assert sup.theta[frontier].max() > 1.05
    np.testing.assert_allclose(sup.theta[~frontier], ordinary[~frontier], atol=1e-8)


def test_super_efficiency_one_dimensional_closed_form():
    sup = super_efficiency(X1, Y1, CRS)
    # Unit 0 (ratio 1) leaves unit 2 (ratio 1) as its reference: score 1; unit 2 likewise.
    np.testing.assert_allclose(sup.theta, [1.0, 0.75, 1.0, 0.5], atol=1e-9)
    X = np.array([2.0, 4.0, 5.0, 3.0, 1.0])
    Y = np.array([2.0, 3.0, 5.0, 1.5, 3.0])
    sup = super_efficiency(X, Y, CRS)
    # Unit 4 has ratio 3; the best of the others has ratio 1, so it could use 3x the input.
    assert sup.theta[4] == pytest.approx(3.0)


def test_super_efficiency_vrs_infeasible_with_crs_fallback():
    X = np.array([2.0, 4.0, 5.0])
    Y = np.array([2.0, 3.0, 9.0])  # unit 2 has more output than any convex mix of the others
    sup = super_efficiency(X, Y, VRS, fallback=True)
    assert sup.infeasible_vrs.tolist() == [False, False, True]
    assert sup.basis[2] == "crs-fallback"
    assert sup.theta[2] == pytest.approx(scores(X[2:], Y[2:], X[:2], Y[:2], CRS)[0])
    plain = super_efficiency(X, Y, VRS, fallback=False)
    assert np.isnan(plain.theta[2]) and plain.basis[2] == "infeasible"


def _labels(X, Y):
    return returns_to_scale(
        dea(X, Y, CRS, slacks=False).theta,
        dea(X, Y, VRS, slacks=False).theta,
        dea(X, Y, NIRS, slacks=False).theta,
    )


def test_returns_to_scale_from_scores():
    # Unit 3 is below its peers' most productive scale; units 4 and 5 are above it.
    X = np.append(X1, [9.0, 12.0])
    Y = np.append(Y1, [6.0, 8.0])
    assert _labels(X, Y).tolist() == ["crs", "crs", "crs", "irs", "drs", "drs"]


def test_returns_to_scale_is_crs_when_scale_efficient_even_if_weights_are_not_unique():
    # A unit whose CRS and VRS scores agree is scale efficient however its CRS weights sum.
    # Unit 2 duplicates the ratio of unit 0 at a different size and lies inside the VRS hull.
    X = np.array([2.0, 4.0, 6.0, 8.0])
    Y = np.array([2.0, 4.0, 5.0, 6.0])
    crs = dea(X, Y, CRS, slacks=False).theta
    vrs = dea(X, Y, VRS, slacks=False).theta
    same = np.isclose(crs, vrs)
    assert same.any()
    assert (_labels(X, Y)[same] == "crs").all()


def test_nirs_model_scores_only():
    nirs = dea(X1, Y1, NIRS, slacks=False).theta
    crs = dea(X1, Y1, CRS, slacks=False).theta
    vrs = dea(X1, Y1, VRS, slacks=False).theta
    assert np.all(nirs >= crs - 1e-9) and np.all(nirs <= vrs + 1e-9)
    with pytest.raises(ValueError):
        dea(X1, Y1, NIRS)


def test_input_validation():
    with pytest.raises(ValueError):
        dea(X1, Y1, "other")
    with pytest.raises(ValueError):
        dea(np.array([-1.0, 2.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        dea(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0]))


def test_infeasible_slack_phase_raises_instead_of_reporting_zero_slacks(monkeypatch):
    import types

    import peerfrontier.dea as dea_module

    real = dea_module.linprog

    def broken(c, **kwargs):
        if kwargs.get("A_eq") is not None and kwargs.get("A_ub") is None:
            return types.SimpleNamespace(status=2, x=None)
        return real(c, **kwargs)

    monkeypatch.setattr(dea_module, "linprog", broken)
    with pytest.raises(RuntimeError, match="slack phase infeasible"):
        dea(X1, Y1, CRS)
    # Without the slack phase the same data still scores.
    np.testing.assert_allclose(
        dea(X1, Y1, CRS, slacks=False).theta, [1.0, 0.75, 1.0, 0.5], atol=1e-9
    )
