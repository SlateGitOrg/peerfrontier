"""Simar-Wilson (1998) smoothed homogeneous bootstrap for input-oriented VRS DEA scores.

DEA scores are biased upwards in finite samples because the estimated frontier is built
from the observed branches. The bootstrap treats the estimated frontier as the truth and
asks how far the same estimator would sit from it:

1. Score every branch under VRS: theta_i in (0, 1].
2. Smooth the distribution of scores near the boundary at 1 by reflection: the pool is
   {theta_i} and {2 - theta_i}; the bandwidth h is Silverman's rule on the pool.
3. Draw beta* from the pool, add h * N(0, 1), reflect values above 1 back below it, and
   rescale around the mean of the draws so the variance matches the original scores.
4. Pseudo inputs x*_i = (theta_i / theta*_i) * x_i, outputs unchanged: a pseudo sample whose
   frontier is the estimated one.
5. Score the original points against the pseudo reference set: theta_i^*.
6. Repeat B times. bias_i = mean(theta_i^*) - theta_i; corrected = theta_i - bias_i;
   a percentile interval [theta_i - q_hi, theta_i - q_lo] comes from the quantiles of
   theta_i^* - theta_i, capped at 1.

The interval is the raw Simar-Wilson interval. It is not forced to contain the reported
score: for a branch whose bias correction is not applied, the reported score is theta_i, which
sits at or above the interval because the bootstrap bias is positive.

Bias correction adds variance (roughly four times the bootstrap variance), so following
Simar and Wilson (2000) it is applied only where the variance-to-squared-bias ratio is
below 1/3; elsewhere the original score is reported.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from peerfrontier.dea import VRS, scores

VARIANCE_RATIO = 1.0 / 3.0


def silverman_bandwidth(sample: np.ndarray) -> float:
    """Silverman's rule-of-thumb bandwidth: 0.9 * min(sd, IQR / 1.34) * n^(-1/5)."""
    sample = np.asarray(sample, dtype=float)
    sd = float(np.std(sample, ddof=1))
    q75, q25 = np.percentile(sample, [75, 25])
    spread = min(sd, float(q75 - q25) / 1.34) if q75 > q25 else sd
    return 0.9 * spread * len(sample) ** (-0.2)


def smoothed_draw(theta: np.ndarray, h: float, rng: np.random.Generator) -> np.ndarray:
    """One reflected, smoothed, variance-corrected draw of pseudo efficiencies in (0, 1]."""
    n = len(theta)
    pool = np.concatenate([theta, 2.0 - theta])
    beta = rng.choice(pool, size=n, replace=True)
    smooth = beta + h * rng.standard_normal(n)
    smooth = np.where(smooth > 1.0, 2.0 - smooth, smooth)
    var = float(np.var(theta, ddof=1))
    centre = float(beta.mean())
    scaled = centre + (smooth - centre) / np.sqrt(1.0 + h * h / var) if var > 0 else smooth
    return np.clip(scaled, 1e-6, 1.0)


def _score_chunk(args: tuple) -> np.ndarray:
    """Worker: score the original points against each pseudo reference set in a chunk."""
    X, Y, stars = args
    return np.array([scores(X, Y, X * s[:, None], Y, VRS) for s in stars])


@dataclass(frozen=True)
class BootstrapResult:
    theta: np.ndarray  # original VRS scores
    bias: np.ndarray  # mean(theta*) - theta
    variance: np.ndarray  # bootstrap variance of theta*
    corrected: np.ndarray  # reported score: bias-corrected where warranted
    applied: np.ndarray  # bool, bias correction applied
    lower: np.ndarray
    upper: np.ndarray
    bandwidth: float
    reps: int
    level: float


def bootstrap_vrs(
    X,
    Y,
    reps: int = 2000,
    seed: int = 5,
    level: float = 0.95,
    variance_ratio: float = VARIANCE_RATIO,
    workers: int = 1,
) -> BootstrapResult:
    """Smoothed homogeneous bootstrap of VRS input efficiency for every branch.

    All random draws are made up front in one stream, so the result does not depend on
    `workers`; extra workers only split the LPs across processes.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if reps < 2:
        raise ValueError("reps must be at least 2")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    theta = np.minimum(scores(X, Y, X, Y, VRS), 1.0)
    if not np.all(np.isfinite(theta)):
        raise ValueError("VRS scores must be finite for every branch")
    h = silverman_bandwidth(np.concatenate([theta, 2.0 - theta]))
    rng = np.random.default_rng(seed)
    # Row b holds the factors theta_i / theta*_i that inflate the inputs of replicate b.
    factors = np.array([theta / smoothed_draw(theta, h, rng) for _ in range(reps)])
    workers = max(1, min(workers, reps))
    if workers == 1:
        boot = _score_chunk((X, Y, factors))
    else:
        chunks = [(X, Y, part) for part in np.array_split(factors, workers * 4)]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            boot = np.vstack(list(pool.map(_score_chunk, chunks)))
    # A branch the pseudo technology cannot reach under VRS has no score in that replicate.
    mean = np.nanmean(boot, axis=0)
    var = np.nanvar(boot, axis=0, ddof=1)
    bias = mean - theta
    applied = (bias > 0) & (var < variance_ratio * bias**2)
    corrected = np.where(applied, theta - bias, theta)
    alpha = (1.0 - level) / 2.0
    delta = boot - theta
    q_lo = np.nanquantile(delta, alpha, axis=0)
    q_hi = np.nanquantile(delta, 1.0 - alpha, axis=0)
    # The true efficiency is approximated by theta - (theta* - theta), so the interval is
    # [theta - q_hi, theta - q_lo] for the quantiles q of the differences theta* - theta.
    # Raw percentile interval, capped at 1 because true efficiency cannot exceed it. It is not
    # stretched to contain the reported score: it is an interval for the true efficiency, and
    # the reported score of a branch left uncorrected can lie above it.
    lower = theta - q_hi
    upper = np.minimum(theta - q_lo, 1.0)
    return BootstrapResult(theta, bias, var, corrected, applied, lower, upper, h, reps, level)
