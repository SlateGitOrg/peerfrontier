import json

import numpy as np
import pandas as pd

from peerfrontier.data import INPUTS, OUTPUTS, year_frame
from peerfrontier.generate import (
    DIGITAL_INPUT_FACTOR,
    FTE_COEF,
    OPEX_COEF,
    TECH_CHANGE,
    generate_network,
    write_network,
)


def test_shape_and_columns(network):
    branches, annual, _ = network
    assert len(branches) == 60
    assert list(branches.columns) == ["id", "region", "type"]
    assert set(branches["type"]) == {"downtown", "suburban", "rural", "business_lending"}
    assert len(annual) == 120
    assert set(annual["year"]) == {2024, 2025}
    assert list(annual.columns) == ["branch", "year", *INPUTS, *OUTPUTS]
    assert (annual[INPUTS + OUTPUTS] > 0).all().all()


def test_generation_is_deterministic():
    a = generate_network(29)
    b = generate_network(29)
    pd.testing.assert_frame_equal(a[1], b[1])
    assert a[2] == b[2]
    c = generate_network(30)
    assert not a[1].equals(c[1])


def test_frontier_branches_use_exactly_the_linear_minimum(network):
    _, annual, truth = network
    f24 = year_frame(annual, 2024)
    f25 = year_frame(annual, 2025)
    for b in truth["planted"]["frontier_both_years"]:
        y24 = f24.loc[b, OUTPUTS].to_numpy(float)
        y25 = f25.loc[b, OUTPUTS].to_numpy(float)
        assert f24.loc[b, "fte"] == np.float64(round(y24 @ FTE_COEF, 6))
        assert f24.loc[b, "opex_k"] == np.float64(round(y24 @ OPEX_COEF, 4))
        assert f25.loc[b, "fte"] == np.float64(round(DIGITAL_INPUT_FACTOR * (y25 @ FTE_COEF), 6))


def test_true_efficiency_matches_inputs(network):
    _, annual, truth = network
    f25 = year_frame(annual, 2025)
    for b in ("B02", "B11", "B30"):
        y = f25.loc[b, OUTPUTS].to_numpy(float)
        implied = DIGITAL_INPUT_FACTOR * (y @ FTE_COEF) / f25.loc[b, "fte"]
        assert abs(implied - truth["efficiency"]["2025"][b]) < 1e-5


def test_planted_structure(network):
    _, _, truth = network
    planted = truth["planted"]
    assert len(planted["frontier_both_years"]) == 10
    assert len(planted["declining"]) == 6
    assert not set(planted["declining"]) & set(planted["frontier_both_years"])
    assert set(planted["specialists"].values()) <= set(planted["frontier_both_years"])
    assert truth["technical_change"] == TECH_CHANGE
    assert abs(TECH_CHANGE - 1.0526) < 1e-3
    e24, e25 = truth["efficiency"]["2024"], truth["efficiency"]["2025"]
    for b in planted["declining"]:
        assert abs(e25[b] / e24[b] - 0.8) < 1e-5
    for b in planted["frontier_both_years"]:
        assert e24[b] == 1.0 and e25[b] == 1.0


def test_specialists_are_extreme(network, frame24):
    _, _, truth = network
    hub = truth["planted"]["specialists"]["business_lending_hub"]
    star = truth["planted"]["specialists"]["downtown_high_volume"]
    mean = frame24[OUTPUTS].mean()
    assert frame24.loc[hub, "teller_txn_k"] < 0.06 * mean["teller_txn_k"]
    assert frame24.loc[hub, "consumer_loans_m"] > 4.0 * mean["consumer_loans_m"]
    assert frame24.loc[star, "teller_txn_k"] > 2.5 * mean["teller_txn_k"]


def test_write_network_files(tmp_path):
    out = write_network(tmp_path / "x", 29)
    assert {p.name for p in out.iterdir()} == {"branches.csv", "annual.csv", "truth.json"}
    truth = json.loads((out / "truth.json").read_text())
    assert truth["seed"] == 29
    annual = pd.read_csv(out / "annual.csv")
    assert len(annual) == 120
