import numpy as np
from scipy.stats import spearmanr

from peerfrontier.ratios import ratio_table
from peerfrontier.scoring import score_table


def test_crs_recovers_true_efficiency(frame25, truth25):
    table = score_table(frame25)
    rho = spearmanr(table["crs"], truth25)[0]
    assert rho >= 0.85
    worst_true = set(np.argsort(truth25, kind="stable")[:15])
    lowest_scores = set(np.argsort(table["crs"].to_numpy(), kind="stable")[:20])
    assert len(worst_true & lowest_scores) >= 12


def test_cost_ratio_ranking_is_worse_than_dea(frame25, truth25):
    table = score_table(frame25)
    ratios = ratio_table(frame25)
    rho_dea = spearmanr(table["crs"], truth25)[0]
    rho_cost = spearmanr(-ratios["cost_per_txn"], truth25)[0]
    assert rho_cost < rho_dea
    assert rho_dea - rho_cost > 0.3


def test_specialists_are_efficient_but_look_poor_by_ratio(network, frame25):
    spec = network[2]["planted"]["specialists"]
    table = score_table(frame25)
    for b in spec.values():
        assert table.loc[b, "crs"] > 1 - 1e-6
    hub = spec["business_lending_hub"]
    assert table.loc[hub, "cost_rank"] >= 46  # bottom quartile of 60
    assert table.loc[hub, "cost_rank"] > table.loc[spec["downtown_high_volume"], "cost_rank"]


def test_score_table_columns_and_ranks(frame25):
    t = score_table(frame25)
    assert (t["vrs"] >= t["crs"] - 1e-9).all()
    assert np.allclose(t["scale_eff"], t["crs"] / t["vrs"])
    assert sorted(t["super_rank"]) == list(range(1, 61))
    assert sorted(t["cost_rank"]) == list(range(1, 61))
    assert t["rts"].isin(["irs", "crs", "drs"]).all()
    # Scale-efficient branches (CRS score equals VRS score) are always labelled crs.
    assert (t.loc[t["scale_eff"] > 1 - 1e-6, "rts"] == "crs").all()
    assert (t.loc[t["scale_eff"] < 1 - 1e-6, "rts"] != "crs").all()
    assert t.loc[t["super_rank"] == 1, "crs"].iloc[0] > 1 - 1e-6
    assert (t["vrs_super_basis"] != "vrs").sum() >= 1  # the specialists
