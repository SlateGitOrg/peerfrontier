"""Single-ratio comparisons that DEA is measured against."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Fully loaded annual cost of one staff FTE, in $k (salary and benefits).
STAFF_COST_PER_FTE_K = 70.0


def rank_ascending(values: pd.Series) -> pd.Series:
    """Rank 1 = smallest value. Ties break on the index, so ranks are unique and stable."""
    order = sorted(range(len(values)), key=lambda i: (values.iloc[i], str(values.index[i])))
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return pd.Series(ranks, index=values.index)


def rank_descending(values: pd.Series) -> pd.Series:
    """Rank 1 = largest value, ties broken on the index."""
    order = sorted(range(len(values)), key=lambda i: (-values.iloc[i], str(values.index[i])))
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return pd.Series(ranks, index=values.index)


def ratio_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Cost per teller transaction and companion ratios for a year frame.

    `cost_per_txn` is dollars per teller transaction: (staff cost + opex, in $k) divided by
    transactions (in thousands). Lower is better for every ratio, and ranks run from 1 (best).
    """
    total_cost_k = frame["fte"] * STAFF_COST_PER_FTE_K + frame["opex_k"]
    out = pd.DataFrame(index=frame.index)
    out["total_cost_k"] = total_cost_k
    out["cost_per_txn"] = total_cost_k / frame["teller_txn_k"]
    out["cost_per_account"] = total_cost_k * 1000.0 / frame["new_accounts"]
    out["fte_per_loan_m"] = frame["fte"] / frame["consumer_loans_m"]
    for col in ("cost_per_txn", "cost_per_account", "fte_per_loan_m"):
        out[f"{col}_rank"] = rank_ascending(out[col])
    return out
