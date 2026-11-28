"""Seeded synthetic branch network with a known frontier.

Technology. Minimal inputs are fixed linear combinations of the three outputs:

    fte_min    = a . y        opex_min = b . y

so the true technology has constant returns to scale and the true input-oriented efficiency
of a branch is fte_min / fte = opex_min / opex. Output mixes depend on branch type.

Structure planted for the analysis to recover:

* 10 branches sit on the frontier in both years, including two specialists: a business
  lending hub (4% of the average teller volume, 5x the average loans) and a downtown branch
  with 3x the average teller volume. Everyone else has efficiency exp(-|N(0, 0.25)|).
* In 2025 the same outputs need 5% less of both inputs (digital adoption), a true technical
  change of 1 / 0.95.
* Six inefficient branches lose 20% of their efficiency in 2025 (staff turnover).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

N_BRANCHES = 60
TYPE_COUNTS = {"downtown": 10, "suburban": 24, "rural": 17, "business_lending": 9}
# Efficient branches per type, specialists included.
FRONTIER_COUNTS = {"downtown": 2, "suburban": 4, "rural": 2, "business_lending": 2}
N_DECLINING = 6
DECLINE_FACTOR = 0.8
DIGITAL_INPUT_FACTOR = 0.95
TECH_CHANGE = 1.0 / DIGITAL_INPUT_FACTOR
EFFICIENCY_SIGMA = 0.25
OUTPUT_DRIFT_SIGMA = 0.05

# Fixed linear technology: inputs per unit of (teller txns k, new accounts, loans $M).
FTE_COEF = np.array([0.045, 0.0045, 0.16])
OPEX_COEF = np.array([0.8, 0.35, 9.0])

BASE_OUTPUT = np.array([120.0, 900.0, 40.0])
# Output multipliers by branch type (relative to the network average).
TYPE_MIX = {
    "downtown": np.array([2.0, 0.9, 0.6]),
    "suburban": np.array([0.9, 1.4, 1.3]),
    "rural": np.array([0.6, 0.6, 0.6]),
    "business_lending": np.array([0.25, 0.3, 2.0]),
}
REGIONS = ["North", "South", "East", "West"]


def _round_outputs(y: np.ndarray) -> np.ndarray:
    out = y.copy()
    out[:, 0] = np.round(out[:, 0], 1)
    out[:, 1] = np.round(out[:, 1])
    out[:, 2] = np.round(out[:, 2], 2)
    return out


def _minimal_inputs(y: np.ndarray) -> np.ndarray:
    return np.column_stack([y @ FTE_COEF, y @ OPEX_COEF])


def generate_network(seed: int = 29) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (branches, annual, truth) for a seeded network."""
    rng = np.random.default_rng(seed)
    ids = [f"B{i:02d}" for i in range(1, N_BRANCHES + 1)]
    types = [t for t, c in TYPE_COUNTS.items() for _ in range(c)]
    order = rng.permutation(N_BRANCHES)
    types = [types[i] for i in order]
    regions = [REGIONS[i] for i in rng.integers(0, len(REGIONS), N_BRANCHES)]

    mix = np.array([TYPE_MIX[t] for t in types])
    y2024 = BASE_OUTPUT * mix * np.exp(rng.normal(0.0, 0.25, (N_BRANCHES, 3)))

    by_type = {t: [i for i, ty in enumerate(types) if ty == t] for t in TYPE_COUNTS}
    hub = by_type["business_lending"][0]
    downtown_star = by_type["downtown"][0]
    mean_out = y2024.mean(axis=0)
    y2024[hub] = [0.04 * mean_out[0], 0.5 * mean_out[1], 5.0 * mean_out[2]]
    y2024[downtown_star] = [3.0 * mean_out[0], 0.9 * mean_out[1], 0.5 * mean_out[2]]

    frontier: list[int] = [hub, downtown_star]
    for t, count in FRONTIER_COUNTS.items():
        pool = [i for i in by_type[t] if i not in frontier]
        extra = count - sum(1 for i in frontier if types[i] == t)
        frontier += [int(i) for i in rng.choice(pool, size=extra, replace=False)]
    frontier_set = set(frontier)

    eff2024 = np.exp(-np.abs(rng.normal(0.0, EFFICIENCY_SIGMA, N_BRANCHES)))
    for i in frontier_set:
        eff2024[i] = 1.0
    candidates = [i for i in range(N_BRANCHES) if i not in frontier_set and eff2024[i] > 0.6]
    declining = sorted(int(i) for i in rng.choice(candidates, size=N_DECLINING, replace=False))
    eff2025 = eff2024.copy()
    eff2025[declining] *= DECLINE_FACTOR

    y2025 = y2024 * np.exp(rng.normal(0.0, OUTPUT_DRIFT_SIGMA, (N_BRANCHES, 3)))
    y2024, y2025 = _round_outputs(y2024), _round_outputs(y2025)

    x2024 = _minimal_inputs(y2024) / eff2024[:, None]
    x2025 = DIGITAL_INPUT_FACTOR * _minimal_inputs(y2025) / eff2025[:, None]

    rows = []
    for year, x, y in ((2024, x2024, y2024), (2025, x2025, y2025)):
        for i, bid in enumerate(ids):
            rows.append(
                {
                    "branch": bid,
                    "year": year,
                    "fte": round(float(x[i, 0]), 6),
                    "opex_k": round(float(x[i, 1]), 4),
                    "teller_txn_k": float(y[i, 0]),
                    "new_accounts": int(y[i, 1]),
                    "consumer_loans_m": float(y[i, 2]),
                }
            )
    annual = pd.DataFrame(rows)
    branches = pd.DataFrame({"id": ids, "region": regions, "type": types})

    truth = {
        "seed": seed,
        "technical_change": TECH_CHANGE,
        "digital_input_factor": DIGITAL_INPUT_FACTOR,
        "efficiency": {
            "2024": {b: round(float(e), 6) for b, e in zip(ids, eff2024, strict=True)},
            "2025": {b: round(float(e), 6) for b, e in zip(ids, eff2025, strict=True)},
        },
        "planted": {
            "frontier_both_years": sorted(ids[i] for i in frontier_set),
            "specialists": {
                "business_lending_hub": ids[hub],
                "downtown_high_volume": ids[downtown_star],
            },
            "declining": [ids[i] for i in declining],
            "decline_factor": DECLINE_FACTOR,
        },
    }
    return branches, annual, truth


def write_network(out: str | Path, seed: int = 29) -> Path:
    """Write branches.csv, annual.csv and truth.json to a directory."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    branches, annual, truth = generate_network(seed)
    branches.to_csv(out_dir / "branches.csv", index=False)
    annual.to_csv(out_dir / "annual.csv", index=False)
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=2, sort_keys=True) + "\n")
    return out_dir
