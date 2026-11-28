import numpy as np
import pytest

from peerfrontier.data import matrices, year_frame
from peerfrontier.generate import generate_network


@pytest.fixture(scope="session")
def network():
    branches, annual, truth = generate_network(29)
    return branches, annual, truth


@pytest.fixture(scope="session")
def frame25(network):
    return year_frame(network[1], 2025)


@pytest.fixture(scope="session")
def frame24(network):
    return year_frame(network[1], 2024)


@pytest.fixture(scope="session")
def xy25(frame25):
    return matrices(frame25)


@pytest.fixture(scope="session")
def truth25(network, frame25):
    truth = network[2]
    return np.array([truth["efficiency"]["2025"][b] for b in frame25.index])


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    from peerfrontier.generate import write_network

    return write_network(tmp_path_factory.mktemp("net"), 29)
