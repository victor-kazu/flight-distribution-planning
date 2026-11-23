from itertools import islice

import pytest

from flight_planning import (
    Flight,
    Itinerary,
    Network,
    ProblemConfig,
    SpaceTimeGraph,
    iter_passengers,
    make_fleet,
)


def test_fleet() -> None:
    fleet = make_fleet()
    assert len(fleet) == 400
    assert fleet[0].id == "A001" and fleet[-1].id == "A400"
    assert all(aircraft.capacity == 200 for aircraft in fleet)
    assert make_fleet(ProblemConfig(fleet_size=1000))[0].id == "A0001"


def test_passengers_follow_demand(network: Network) -> None:
    first = list(islice(iter_passengers(network), 3))
    assert [p.id for p in first] == ["P000001", "P000002", "P000003"]
    assert all((p.origin, p.destination) == ("MA", "BE") for p in first)
    assert sum(1 for _ in iter_passengers(network)) == 242_000


def _flight(graph: SpaceTimeGraph, fid: str, o: str, d: str, hour: int) -> Flight:
    return Flight(fid, "A001", graph.slot(o, d, hour * 60))


def test_direct_itinerary(graph: SpaceTimeGraph) -> None:
    trip = Itinerary((_flight(graph, "V1", "SP", "RJ", 8),))
    assert (trip.origin, trip.destination) == ("SP", "RJ")
    assert trip.connections == 0
    assert trip.travel_time == 60
    assert trip.violations(min_connection=60) == []


def test_connection_itinerary(graph: SpaceTimeGraph) -> None:
    # MA -> BR (180 min) lands 09:00, BR -> SP leaves 10:00: exactly 60 min to connect.
    trip = Itinerary((_flight(graph, "V1", "MA", "BR", 6), _flight(graph, "V2", "BR", "SP", 10)))
    assert trip.connections == 1
    assert trip.travel_time == 6 * 60
    assert str(trip.flights[0]) == "V1 [A001] MA>>BR 06:00-09:00"
    assert trip.violations(min_connection=60) == []
    assert "shorter than 120 min" in trip.violations(min_connection=120)[0]


def test_disconnected_itinerary(graph: SpaceTimeGraph) -> None:
    trip = Itinerary((_flight(graph, "V1", "MA", "BR", 6), _flight(graph, "V2", "RJ", "SP", 12)))
    assert "leaves RJ" in trip.violations(min_connection=60)[0]


def test_empty_itinerary_is_rejected() -> None:
    with pytest.raises(ValueError):
        Itinerary(())
