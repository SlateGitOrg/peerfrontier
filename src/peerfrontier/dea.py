"""Input-oriented DEA envelopment models solved as linear programs with HiGHS.

For a unit o with inputs x_o and outputs y_o, evaluated against a reference set (X, Y):

    phase 1:  min theta
              s.t.  sum_j lam_j x_j <= theta * x_o
                    sum_j lam_j y_j >= y_o
                    lam >= 0,  and sum_j lam_j = 1 under variable returns to scale (VRS)

    phase 2:  with theta fixed, max (sum of input slacks + sum of output slacks)
              s.t.  sum_j lam_j x_j + s_in  = theta * x_o
                    sum_j lam_j y_j - s_out = y_o

The projection (target) is theta * x_o - s_in for inputs and y_o + s_out for outputs. Both
phases run on data divided by the reference-set column means, so slacks in phase 2 are
compared in comparable units; slacks are scaled back before they are returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

CRS = "crs"
VRS = "vrs"
NIRS = "nirs"  # non-increasing returns: sum(lambda) <= 1, used only to classify returns to scale

# Slacks below this size (a millionth of the reference-set mean) are treated as zero; the
# LP solver is only exact to about 1e-7.
SLACK_TOL = 1e-6
# Tolerance on score differences when classifying returns to scale.
RTS_TOL = 1e-6


def _check_rts(rts: str) -> None:
    if rts not in (CRS, VRS, NIRS):
        raise ValueError(f"rts must be 'crs' or 'vrs', got {rts!r}")


def _as_matrix(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{name} must be finite and non-negative")
    return a


@dataclass(frozen=True)
class DEAResult:
    """Scores, peer weights, slacks and projections for a set of evaluated units."""

    theta: np.ndarray  # (n,) input-oriented efficiency, nan where the LP is infeasible
    lam: np.ndarray  # (n, m) peer weights over the reference set
    input_slack: np.ndarray  # (n, k_in)
    output_slack: np.ndarray  # (n, k_out)
    input_target: np.ndarray  # theta * x - input_slack
    output_target: np.ndarray  # y + output_slack
    feasible: np.ndarray  # (n,) bool

    @property
    def lambda_sum(self) -> np.ndarray:
        return self.lam.sum(axis=1)


def _phase_one(xo, yo, X, Y, rts):
    m, k_in = X.shape
    k_out = Y.shape[1]
    c = np.zeros(m + 1)
    c[0] = 1.0
    a_ub = np.vstack(
        [
            np.hstack([-xo[:, None], X.T]),
            np.hstack([np.zeros((k_out, 1)), -Y.T]),
        ]
    )
    b_ub = np.concatenate([np.zeros(k_in), -yo])
    a_eq = b_eq = None
    if rts == VRS:
        a_eq = np.concatenate([[0.0], np.ones(m)])[None, :]
        b_eq = [1.0]
    elif rts == NIRS:
        a_ub = np.vstack([a_ub, np.concatenate([[0.0], np.ones(m)])[None, :]])
        b_ub = np.concatenate([b_ub, [1.0]])
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if res.status != 0:
        return None
    return float(res.x[0]), res.x[1:]


def _phase_two(theta, xo, yo, X, Y, rts):
    m, k_in = X.shape
    k_out = Y.shape[1]
    n_var = m + k_in + k_out
    c = np.concatenate([np.zeros(m), -np.ones(k_in + k_out)])
    rows = [
        np.hstack([X.T, np.eye(k_in), np.zeros((k_in, k_out))]),
        np.hstack([Y.T, np.zeros((k_out, k_in)), -np.eye(k_out)]),
    ]
    rhs = [np.zeros(k_in), yo]
    if rts == VRS:
        rows.append(np.concatenate([np.ones(m), np.zeros(k_in + k_out)])[None, :])
        rhs.append(np.array([1.0]))
    a_eq = np.vstack(rows)
    # theta from phase 1 is exact to solver tolerance; widen by a hair if the equality
    # system is rejected as infeasible.
    for bump in (0.0, 1e-9, 1e-7):
        b_eq = np.concatenate([theta * (1.0 + bump) * xo, rhs[1]] + rhs[2:])
        res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if res.status == 0:
            x = res.x
            return x[:m], x[m : m + k_in], x[m + k_in : n_var]
    raise RuntimeError(
        "slack phase infeasible at the phase-1 theta for every tolerance; the solver result "
        "cannot be trusted, so zero slacks are not reported"
    )


def evaluate(Xo, Yo, X, Y, rts: str = CRS, slacks: bool = True) -> DEAResult:
    """Score every row of (Xo, Yo) against the reference set (X, Y).

    The evaluated units need not belong to the reference set; theta can exceed 1 for a unit
    outside the reference technology (used by super-efficiency and Malmquist distances).
    """
    _check_rts(rts)
    if rts == NIRS and slacks:
        raise ValueError("the NIRS model scores only (slacks=False)")
    Xo, Yo = _as_matrix(Xo, "Xo"), _as_matrix(Yo, "Yo")
    X, Y = _as_matrix(X, "X"), _as_matrix(Y, "Y")
    if Xo.shape[0] != Yo.shape[0] or X.shape[0] != Y.shape[0]:
        raise ValueError("inputs and outputs need the same number of units")
    if Xo.shape[1] != X.shape[1] or Yo.shape[1] != Y.shape[1]:
        raise ValueError("evaluated and reference units need the same input/output counts")
    sx = X.mean(axis=0)
    sy = Y.mean(axis=0)
    sx = np.where(sx > 0, sx, 1.0)
    sy = np.where(sy > 0, sy, 1.0)
    Xn, Yn = X / sx, Y / sy
    n, m = Xo.shape[0], X.shape[0]
    theta = np.full(n, np.nan)
    lam = np.zeros((n, m))
    s_in = np.zeros((n, X.shape[1]))
    s_out = np.zeros((n, Y.shape[1]))
    for i in range(n):
        xo, yo = Xo[i] / sx, Yo[i] / sy
        first = _phase_one(xo, yo, Xn, Yn, rts)
        if first is None:
            continue
        theta[i], lam[i] = first
        if slacks:
            lam[i], si, so = _phase_two(theta[i], xo, yo, Xn, Yn, rts)
            s_in[i] = np.where(si > SLACK_TOL, si, 0.0) * sx
            s_out[i] = np.where(so > SLACK_TOL, so, 0.0) * sy
    lam[lam < 1e-10] = 0.0
    feasible = np.isfinite(theta)
    in_target = theta[:, None] * Xo - s_in
    out_target = Yo + s_out
    return DEAResult(theta, lam, s_in, s_out, in_target, out_target, feasible)


def dea(X, Y, rts: str = CRS, slacks: bool = True) -> DEAResult:
    """Score every unit against the full set."""
    return evaluate(X, Y, X, Y, rts, slacks)


def scores(Xo, Yo, X, Y, rts: str = CRS) -> np.ndarray:
    """Theta only (skips the slack phase); the fast path used by the bootstrap."""
    return evaluate(Xo, Yo, X, Y, rts, slacks=False).theta


def returns_to_scale(
    crs: np.ndarray, vrs: np.ndarray, nirs: np.ndarray, tol: float = RTS_TOL
) -> np.ndarray:
    """Classify each unit as 'crs', 'irs' or 'drs' from three scores (Fare-Grosskopf-Lovell).

    Scores are unique even when the peer weights are not, so the label does not depend on
    which optimal solution the solver returns.

    - CRS score equal to the VRS score: the unit is scale efficient, 'crs'.
    - Otherwise NIRS equal to VRS: forbidding scale-up costs nothing, so the unit sits above
      its most productive scale, 'drs'.
    - Otherwise NIRS equal to CRS: the unit sits below it, 'irs'.
    """
    crs, vrs, nirs = (np.asarray(a, dtype=float) for a in (crs, vrs, nirs))
    out = np.where(
        crs >= vrs - tol,
        "crs",
        np.where(nirs >= vrs - tol, "drs", "irs"),
    )
    ok = np.isfinite(crs) & np.isfinite(vrs) & np.isfinite(nirs)
    return np.where(ok, out, "n/a")


@dataclass(frozen=True)
class SuperResult:
    """Andersen-Petersen super-efficiency scores."""

    theta: np.ndarray  # score used (VRS where feasible, else the CRS fallback if enabled)
    basis: np.ndarray  # 'vrs', 'crs-fallback' or 'infeasible' per unit
    infeasible_vrs: np.ndarray  # bool: the VRS super-efficiency LP had no solution


def super_efficiency(X, Y, rts: str = CRS, fallback: bool = True) -> SuperResult:
    """Score each unit against all the others (itself removed from the reference set).

    Units scoring below 1 keep their ordinary score. Under VRS the LP is infeasible for a
    unit whose output vector no convex combination of the others reaches; those units are
    reported in `infeasible_vrs` and, if `fallback`, scored under CRS instead.
    """
    _check_rts(rts)
    X, Y = _as_matrix(X, "X"), _as_matrix(Y, "Y")
    n = X.shape[0]
    theta = np.full(n, np.nan)
    infeasible = np.zeros(n, dtype=bool)
    basis = np.array([rts] * n, dtype=object)
    for i in range(n):
        keep = np.arange(n) != i
        t = scores(X[i : i + 1], Y[i : i + 1], X[keep], Y[keep], rts)[0]
        if np.isnan(t):
            infeasible[i] = rts == VRS
            if rts == VRS and fallback:
                t = scores(X[i : i + 1], Y[i : i + 1], X[keep], Y[keep], CRS)[0]
                basis[i] = "crs-fallback" if np.isfinite(t) else "infeasible"
            else:
                basis[i] = "infeasible"
        theta[i] = t
    return SuperResult(theta, basis.astype(str), infeasible)
