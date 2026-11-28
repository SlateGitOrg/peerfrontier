import pandas as pd

from peerfrontier.ratios import (
    STAFF_COST_PER_FTE_K,
    rank_ascending,
    rank_descending,
    ratio_table,
)


def test_ranks_break_ties_on_index():
    s = pd.Series([2.0, 1.0, 2.0, 3.0], index=["b", "z", "a", "c"])
    assert rank_ascending(s).to_dict() == {"z": 1, "a": 2, "b": 3, "c": 4}
    assert rank_descending(s).to_dict() == {"c": 1, "a": 2, "b": 3, "z": 4}


def test_cost_per_transaction_formula():
    frame = pd.DataFrame(
        {
            "fte": [10.0, 5.0],
            "opex_k": [300.0, 100.0],
            "teller_txn_k": [100.0, 10.0],
            "new_accounts": [500, 100],
            "consumer_loans_m": [20.0, 5.0],
        },
        index=["A", "B"],
    )
    t = ratio_table(frame)
    cost_a = 10 * STAFF_COST_PER_FTE_K + 300
    assert t.loc["A", "total_cost_k"] == cost_a
    assert t.loc["A", "cost_per_txn"] == cost_a / 100
    assert t.loc["B", "cost_per_account"] == (5 * STAFF_COST_PER_FTE_K + 100) * 1000 / 100
    assert t.loc["A", "cost_per_txn_rank"] == 1 and t.loc["B", "cost_per_txn_rank"] == 2
    assert t.loc["A", "fte_per_loan_m"] == 0.5
