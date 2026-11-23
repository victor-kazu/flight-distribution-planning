import pytest

from flight_planning import Network, ProblemConfig, SpaceTimeGraph


@pytest.fixture(scope="session")
def network() -> Network:
    return Network.default()


@pytest.fixture(scope="session")
def graph(network: Network) -> SpaceTimeGraph:
    return SpaceTimeGraph(network, ProblemConfig())
