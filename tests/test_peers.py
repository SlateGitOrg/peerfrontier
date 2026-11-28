import numpy as np
import pytest

from peerfrontier.data import INPUTS, matrices
from peerfrontier.dea import scores
from peerfrontier.scoring import least_efficient, peer_report, score_table


def test_peer_report_lists_weights_and_targets(frame25):
    table = score_table(frame25)
    weak = least_efficient(table, 1)[0]
    rep = peer_report(frame25, weak)
    assert rep.theta == pytest.approx(table.loc[weak, "crs"])
    assert (rep.peers["lambda"] > 0).all()
    assert weak not in rep.peers.index
    # Peers on the frontier and a blend that reproduces the target.
    ids = list(frame25.index)
    X, _ = matrices(frame25)
    blend = sum(w * X[ids.index(p)] for p, w in rep.peers["lambda"].items())
    target = rep.inputs["target"].to_numpy()
    assert np.all(blend <= target + 1e-6)
    for p in rep.peers.index:
        assert table.loc[p, "crs"] > 1 - 1e-6
    assert rep.sentences[0].startswith(f"{weak} needs ")


def test_targets_are_reachable_inputs(frame25):
    rep = peer_report(frame25, "B54")
    X, Y = matrices(frame25)
    i = list(frame25.index).index("B54")
    target = rep.inputs["target"].to_numpy()[None, :]
    again = scores(target, rep.shortfalls["target"].to_numpy()[None, :], X, Y, "crs")[0]
    assert again == pytest.approx(1.0, abs=1e-6)
    assert list(rep.inputs.index) == INPUTS
    assert rep.inputs["actual"].to_numpy() == pytest.approx(X[i])


def test_frontier_branch_report_says_so(frame25):
    rep = peer_report(frame25, "B01")
    assert rep.theta == pytest.approx(1.0)
    assert "frontier" in rep.sentences[0]


def test_unknown_branch(frame25):
    with pytest.raises(KeyError):
        peer_report(frame25, "B99")


def test_output_shortfall_sentence_when_slack_exists():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "fte": [1.0, 1.0],
            "opex_k": [1.0, 1.0],
            "teller_txn_k": [2.0, 2.0],
            "new_accounts": [5.0, 3.0],
            "consumer_loans_m": [1.0, 1.0],
        },
        index=pd.Index(["A", "B"]),
    )
    rep = peer_report(frame, "B", "vrs")
    assert rep.shortfalls.loc["new_accounts", "gain"] == pytest.approx(2.0)
    assert any("Output shortfall: new deposit accounts" in s for s in rep.sentences)
    assert list(rep.peers.index) == ["A"]
