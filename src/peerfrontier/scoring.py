"""Score tables and peer explanations built on the DEA core."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from peerfrontier.data import INPUT_LABELS, INPUTS, OUTPUT_LABELS, OUTPUTS, matrices
from peerfrontier.dea import CRS, NIRS, VRS, dea, returns_to_scale, super_efficiency
from peerfrontier.ratios import rank_descending, ratio_table

EFFICIENT_TOL = 1e-6


def score_table(frame: pd.DataFrame) -> pd.DataFrame:
    """CRS, VRS and scale efficiency, returns to scale, super-efficiency and cost ranks."""
    X, Y = matrices(frame)
    crs = dea(X, Y, CRS, slacks=False)
    vrs = dea(X, Y, VRS, slacks=False)
    nirs = dea(X, Y, NIRS, slacks=False)
    sup_crs = super_efficiency(X, Y, CRS)
    sup_vrs = super_efficiency(X, Y, VRS, fallback=True)
    out = pd.DataFrame(index=frame.index)
    out["crs"] = np.minimum(crs.theta, 1.0)
    out["vrs"] = np.minimum(vrs.theta, 1.0)
    out["scale_eff"] = out["crs"] / out["vrs"]
    out["rts"] = returns_to_scale(crs.theta, vrs.theta, nirs.theta)
    out["super_crs"] = sup_crs.theta
    out["super_vrs"] = sup_vrs.theta
    out["vrs_super_basis"] = sup_vrs.basis
    # Rank on the super-efficiency score (it separates the frontier branches), best first.
    out["super_rank"] = rank_descending(out["super_crs"])
    ratios = ratio_table(frame)
    out["cost_per_txn"] = ratios["cost_per_txn"]
    out["cost_rank"] = ratios["cost_per_txn_rank"]
    return out


@dataclass(frozen=True)
class PeerReport:
    branch: str
    rts: str
    theta: float
    peers: pd.DataFrame  # index: peer id, columns: lambda, fte, opex_k
    inputs: pd.DataFrame  # index: input, columns: actual, target, reduction_pct
    shortfalls: pd.DataFrame  # index: output, columns: actual, target, gain
    sentences: list[str]


def peer_report(frame: pd.DataFrame, branch: str, rts: str = CRS) -> PeerReport:
    """Peers, input targets and output shortfalls for one branch."""
    if branch not in frame.index:
        raise KeyError(branch)
    X, Y = matrices(frame)
    res = dea(X, Y, rts)
    i = list(frame.index).index(branch)
    lam = res.lam[i]
    keep = [j for j in np.argsort(-lam, kind="stable") if lam[j] > 1e-9 and j != i]
    peers = pd.DataFrame(
        {
            "lambda": [lam[j] for j in keep],
            "fte": [X[j, 0] for j in keep],
            "opex_k": [X[j, 1] for j in keep],
        },
        index=pd.Index([frame.index[j] for j in keep], name="peer"),
    )
    inputs = pd.DataFrame(
        {
            "actual": X[i],
            "target": res.input_target[i],
            "reduction_pct": 100.0 * (1.0 - res.input_target[i] / X[i]),
        },
        index=pd.Index(INPUTS, name="input"),
    )
    shortfalls = pd.DataFrame(
        {
            "actual": Y[i],
            "target": res.output_target[i],
            "gain": res.output_slack[i],
        },
        index=pd.Index(OUTPUTS, name="output"),
    )
    theta = float(min(res.theta[i], 1.0))
    return PeerReport(
        branch,
        rts,
        theta,
        peers,
        inputs,
        shortfalls,
        _sentences(branch, theta, peers, inputs, shortfalls),
    )


def _sentences(branch, theta, peers, inputs, shortfalls) -> list[str]:
    if theta >= 1.0 - EFFICIENT_TOL and peers.empty and not (shortfalls["gain"] > 0).any():
        return [f"{branch} is on the frontier: no peers beat it, so its inputs are its target."]
    lines = []
    if theta >= 1.0 - EFFICIENT_TOL:
        lines.append(f"{branch} is on the frontier but still has slack against its reference mix.")
    else:
        lines.append(
            f"{branch} needs {theta:.1%} of its current inputs to produce what it produces now."
        )
    if not peers.empty:
        parts = [f"{p} (weight {w:.2f})" for p, w in peers["lambda"].items()]
        lines.append("Peers that can do so, with their weights: " + ", ".join(parts) + ".")
    for name, row in inputs.iterrows():
        if row["reduction_pct"] > 0.05:
            lines.append(
                f"{INPUT_LABELS[name]} target: {row['target']:.1f} "
                f"against {row['actual']:.1f} now ({row['reduction_pct']:.1f}% lower)."
            )
    for name, row in shortfalls.iterrows():
        if row["gain"] > 1e-6 * max(abs(row["actual"]), 1.0):
            lines.append(
                f"Output shortfall: {OUTPUT_LABELS[name]} could be {row['gain']:.1f} higher "
                f"with those inputs."
            )
    return lines


def least_efficient(table: pd.DataFrame, count: int = 10) -> list[str]:
    """Branch ids with the lowest CRS scores, ties broken by id."""
    order = sorted(table.index, key=lambda b: (table.loc[b, "crs"], str(b)))
    return order[:count]
