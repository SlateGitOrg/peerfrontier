import numpy as np
import pytest

from peerfrontier.bootstrap import (
    _score_chunk,
    bootstrap_vrs,
    silverman_bandwidth,
    smoothed_draw,
)
from peerfrontier.dea import VRS, scores


@pytest.fixture(scope="module")
def boot(xy25):
    X, Y = xy25
    return bootstrap_vrs(X, Y, reps=100, seed=5)


def test_corrected_scores_never_exceed_original(boot):
    assert np.all(boot.corrected <= boot.theta + 1e-12)
    assert np.all(boot.corrected > 0)


def test_intervals_are_the_raw_percentile_interval_of_the_bootstrap_differences(xy25):
    # Recompute the interval from the public pieces: same stream of draws, same LPs.
    X, Y = xy25
    reps, seed, level = 20, 3, 0.9
    got = bootstrap_vrs(X, Y, reps=reps, seed=seed, level=level)
    theta = np.minimum(scores(X, Y, X, Y, VRS), 1.0)
    h = silverman_bandwidth(np.concatenate([theta, 2.0 - theta]))
    rng = np.random.default_rng(seed)
    factors = np.array([theta / smoothed_draw(theta, h, rng) for _ in range(reps)])
    delta = _score_chunk((X, Y, factors)) - theta
    lo = np.nanquantile(delta, 0.05, axis=0)
    hi = np.nanquantile(delta, 0.95, axis=0)
    np.testing.assert_allclose(got.lower, theta - hi, atol=1e-12)
    np.testing.assert_allclose(got.upper, np.minimum(theta - lo, 1.0), atol=1e-12)


def test_intervals_are_not_stretched_to_the_reported_score(boot):
    assert np.all(boot.lower <= boot.upper)
    assert np.all(boot.upper <= 1.0)
    assert np.all(boot.lower > 0)
    # Bootstrap bias is positive, so the interval for the true score sits below theta. A
    # branch that keeps its original score can therefore lie above its own interval.
    assert np.any(~boot.applied & (boot.theta > boot.upper))


def test_bias_is_positive_and_correction_is_selective(boot):
    assert np.mean(boot.bias) > 0.01
    assert 0 < boot.applied.sum() < len(boot.applied)
    # Correction applied exactly where variance is below a third of the squared bias.
    expected = (boot.bias > 0) & (boot.variance < boot.bias**2 / 3)
    np.testing.assert_array_equal(boot.applied, expected)
    np.testing.assert_allclose(
        boot.corrected[boot.applied], (boot.theta - boot.bias)[boot.applied], atol=1e-12
    )
    np.testing.assert_array_equal(boot.corrected[~boot.applied], boot.theta[~boot.applied])


def test_same_seed_repeats_exactly_across_worker_counts(xy25, boot):
    X, Y = xy25
    again = bootstrap_vrs(X, Y, reps=100, seed=5, workers=2)
    for field in ("theta", "bias", "variance", "corrected", "lower", "upper"):
        np.testing.assert_array_equal(getattr(again, field), getattr(boot, field))
    other = bootstrap_vrs(X, Y, reps=12, seed=6)
    assert not np.array_equal(other.bias, bootstrap_vrs(X, Y, reps=12, seed=7).bias)


def test_bias_shrinks_towards_true_efficiency_for_a_frontier_branch(boot, truth25, frame25):
    # B40 is truly 0.964 efficient but looks fully efficient; the corrected interval reaches
    # below 1 and covers the truth.
    i = list(frame25.index).index("B40")
    assert boot.theta[i] == pytest.approx(1.0)
    assert boot.lower[i] < truth25[i] < 1.0 + 1e-12


def test_silverman_bandwidth_matches_formula():
    sample = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    sd = np.std(sample, ddof=1)
    iqr = np.subtract(*np.percentile(sample, [75, 25]))
    assert silverman_bandwidth(sample) == pytest.approx(0.9 * min(sd, iqr / 1.34) * 6**-0.2)


def test_smoothed_draw_stays_in_unit_interval_and_keeps_spread():
    theta = np.concatenate([np.ones(10), np.linspace(0.4, 0.95, 50)])
    h = silverman_bandwidth(np.concatenate([theta, 2 - theta]))
    rng = np.random.default_rng(0)
    draws = np.array([smoothed_draw(theta, h, rng) for _ in range(400)])
    assert draws.max() <= 1.0 and draws.min() > 0
    assert np.var(draws) == pytest.approx(np.var(theta), rel=0.25)
    assert (draws == 1.0).mean() < 0.15  # reflection smooths the boundary mass


def test_argument_validation(xy25):
    X, Y = xy25
    with pytest.raises(ValueError):
        bootstrap_vrs(X, Y, reps=1)
    with pytest.raises(ValueError):
        bootstrap_vrs(X, Y, reps=5, level=1.5)


def test_bootstrap_tracks_the_generators_true_efficiency(boot, truth25):
    # The generator knows each branch's true efficiency. With 60 branches and five inputs and
    # outputs the raw intervals under-cover (see README), so the coverage bound is a regression
    # floor, not the nominal 95%.
    covered = np.mean((boot.lower <= truth25 + 1e-12) & (truth25 <= boot.upper + 1e-12))
    assert covered > 0.25
    # The VRS score overstates efficiency on average, and the selective correction moves the
    # reported score toward the truth, never away from it on average.
    raw_error = np.mean(boot.theta - truth25)
    corrected_error = np.mean(boot.corrected - truth25)
    assert raw_error > 0.01
    assert 0 < corrected_error < raw_error
