"""Input-oriented Malmquist productivity index from CRS distance functions.

With theta^s(x, y) the CRS input efficiency of a point against the frontier of period s
(1 = on the frontier, above 1 = outside it, which the cross-period terms allow):

    efficiency change  EC = theta^1(x1, y1) / theta^0(x0, y0)            catch-up
    technical change   TC = [ theta^0(x1, y1)/theta^1(x1, y1)
                              * theta^0(x0, y0)/theta^1(x0, y0) ] ** 0.5   frontier shift
    Malmquist index    M  = EC * TC
                          = [ theta^0(x1,y1)/theta^0(x0,y0) * theta^1(x1,y1)/theta^1(x0,y0) ] ** 0.5

Values above 1 mean improvement: a branch that needs fewer inputs per unit of output relative
to the frontier (EC) or a frontier that needs fewer inputs for the same outputs (TC). Four LPs
per branch: two own-period scores and two cross-period scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from peerfrontier.dea import CRS, scores


@dataclass(frozen=True)
class MalmquistResult:
    index: np.ndarray
    efficiency_change: np.ndarray
    technical_change: np.ndarray
    theta_00: np.ndarray  # period-0 point against period-0 frontier
    theta_11: np.ndarray  # period-1 point against period-1 frontier
    theta_10: np.ndarray  # period-1 point against period-0 frontier
    theta_01: np.ndarray  # period-0 point against period-1 frontier


def malmquist(X0, Y0, X1, Y1) -> MalmquistResult:
    """Decompose productivity change between two periods for the same ordered units."""
    X0, Y0, X1, Y1 = (np.asarray(a, dtype=float) for a in (X0, Y0, X1, Y1))
    if X0.shape != X1.shape or Y0.shape != Y1.shape or X0.shape[0] != Y0.shape[0]:
        raise ValueError("both periods need the same units, inputs and outputs")
    t00 = scores(X0, Y0, X0, Y0, CRS)
    t11 = scores(X1, Y1, X1, Y1, CRS)
    t10 = scores(X1, Y1, X0, Y0, CRS)
    t01 = scores(X0, Y0, X1, Y1, CRS)
    ec = t11 / t00
    tc = np.sqrt((t10 / t11) * (t00 / t01))
    return MalmquistResult(ec * tc, ec, tc, t00, t11, t10, t01)
