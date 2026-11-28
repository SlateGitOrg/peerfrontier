"""Column names and CSV loading for the branch network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INPUTS = ["fte", "opex_k"]
OUTPUTS = ["teller_txn_k", "new_accounts", "consumer_loans_m"]
YEARS = (2024, 2025)

INPUT_LABELS = {"fte": "Staff FTE", "opex_k": "Non-staff opex ($k)"}
OUTPUT_LABELS = {
    "teller_txn_k": "teller transactions (k)",
    "new_accounts": "new deposit accounts",
    "consumer_loans_m": "consumer loans ($M)",
}


class DataError(ValueError):
    """Raised when the data directory is missing files or columns."""


def load(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read branches.csv and annual.csv from a directory."""
    d = Path(data_dir)
    try:
        branches = pd.read_csv(d / "branches.csv")
        annual = pd.read_csv(d / "annual.csv")
    except FileNotFoundError as exc:
        raise DataError(
            f"{exc.filename} not found; run `peerfrontier generate --out {d}` first"
        ) from exc
    missing = [c for c in ["branch", "year", *INPUTS, *OUTPUTS] if c not in annual.columns]
    if missing:
        raise DataError(f"annual.csv is missing columns: {', '.join(missing)}")
    return branches, annual


def year_frame(annual: pd.DataFrame, year: int) -> pd.DataFrame:
    """Rows for one year, indexed by branch id and sorted by id."""
    sub = annual[annual["year"] == year].set_index("branch").sort_index()
    if sub.empty:
        raise DataError(f"no rows for year {year}")
    return sub


def matrices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Input and output matrices of a year frame."""
    return frame[INPUTS].to_numpy(float), frame[OUTPUTS].to_numpy(float)
