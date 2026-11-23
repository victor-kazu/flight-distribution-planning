import random
from dataclasses import replace
from itertools import pairwise

import pytest

from flight_planning import (
    Airport,
    DailyPlan,
    Flight,
    Itinerary,
    Network,
    PassengerAllocation,
    PassengerGroup,
    ProblemConfig,
    SpaceTimeGraph,
    allocate_passengers,
)
from flight_planning.space_time import FlightSlot

H = 60  # one hour, in minutes


def _tiny_network(demand: dict[tuple[str, str], int]) -> Network:
    """Four airports, one hour apart from each other."""
    codes = ["AA", "BB", "CC", "DD"]
    times = {(o, d): H for o in codes for d in codes if o != d}
    return Network([Airport(code, code) for code in codes], times, demand)


def _plan(*legs: tuple[str, str, int]) -> DailyPlan:
    """One aircraft per leg, so the plan is valid whatever the legs are."""
    return DailyPlan.from_routes(
        {
            f"A{number:03d}": [FlightSlot(hour * H, origin, destination, (hour + 1) * H)]
            for number, (origin, destination, hour) in enumerate(legs, start=1)
        }
    )


def _trips(allocation: PassengerAllocation) -> list[tuple[int, list[str]]]:
    """Groups as (size, [route of each leg with its departure hour])."""
    return [
        (
            group.size,
            [f"{f.origin}{f.destination}@{f.departure // H}" for f in group.itinerary.flights],
        )
        for group in allocation.groups
    ]


SMALL = ProblemConfig(aircraft_capacity=10)


def test_direct_flights_are_filled_up_to_capacity() -> None:
    network = _tiny_network({("AA", "BB"): 25})
    plan = _plan(("AA", "BB", 6), ("AA", "BB", 9))
    allocation = allocate_passengers(plan, network, SMALL)

    assert _trips(allocation) == [(10, ["AABB@6"]), (10, ["AABB@9"])]
    assert allocation.served == 20
    assert dict(allocation.unserved) == {("AA", "BB"): 5}
    assert allocation.seat_occupancy == 1.0
    assert allocation.is_valid(network, SMALL)


def test_direct_flight_is_preferred_to_a_faster_looking_connection() -> None:
    network = _tiny_network({("AA", "CC"): 10})
    plan = _plan(("AA", "BB", 6), ("BB", "CC", 8), ("AA", "CC", 15))
    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [(10, ["AACC@15"])]


def test_connection_needs_the_minimum_time_on_the_ground() -> None:
    network = _tiny_network({("AA", "CC"): 10})
    # AA>>BB lands 07:00: the 07:00 departure is too tight, the 08:00 one is fine.
    plan = _plan(("AA", "BB", 6), ("BB", "CC", 7), ("BB", "CC", 8))
    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [(10, ["AABB@6", "BBCC@8"])]

    no_time = allocate_passengers(plan, network, replace(SMALL, min_connection=0))
    assert _trips(no_time) == [(10, ["AABB@6", "BBCC@7"])]


def test_shortest_connection_is_taken_first() -> None:
    network = _tiny_network({("AA", "CC"): 15})
    # Through BB the trip takes 3 h (06:00-09:00); through DD it takes 5 h (06:00-11:00).
    plan = _plan(("AA", "BB", 6), ("BB", "CC", 8), ("AA", "DD", 6), ("DD", "CC", 10))
    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [(10, ["AABB@6", "BBCC@8"]), (5, ["AADD@6", "DDCC@10"])]
    assert allocation.total_travel_time == 10 * 3 * H + 5 * 5 * H
    assert allocation.mean_travel_time == pytest.approx(allocation.total_travel_time / 15)


def test_passengers_wait_as_little_as_possible_at_the_hub() -> None:
    network = _tiny_network({("AA", "CC"): 10})
    plan = _plan(("AA", "BB", 6), ("AA", "BB", 9), ("BB", "CC", 11))
    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [(10, ["AABB@9", "BBCC@11"])]


def test_itineraries_that_got_worse_are_queued_again() -> None:
    # AA and DD passengers both want the 08:00 BB>>CC (3 h trips). AA comes first in TAB_OD
    # and fills it, so DD's best option becomes the 10:00 flight (a 5 h trip).
    network = _tiny_network({("AA", "CC"): 10, ("DD", "CC"): 10})
    plan = _plan(("AA", "BB", 6), ("DD", "BB", 6), ("BB", "CC", 8), ("BB", "CC", 10))
    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [
        (10, ["AABB@6", "BBCC@8"]),
        (10, ["DDBB@6", "BBCC@10"]),
    ]


def test_seats_are_shared_between_od_pairs() -> None:
    # Direct AA>>BB passengers take 6 of the 10 seats; only 4 are left to connect to CC.
    network = _tiny_network({("AA", "BB"): 6, ("AA", "CC"): 10})
    plan = _plan(("AA", "BB", 6), ("BB", "CC", 8))
    allocation = allocate_passengers(plan, network, SMALL)

    assert _trips(allocation) == [(6, ["AABB@6"]), (4, ["AABB@6", "BBCC@8"])]
    assert dict(allocation.loads) == {"V0001": 10, "V0002": 4}
    assert dict(allocation.unserved) == {("AA", "CC"): 6}


def test_two_connections_and_the_limit_on_connections() -> None:
    network = _tiny_network({("AA", "DD"): 10})
    plan = _plan(("AA", "BB", 6), ("BB", "CC", 8), ("CC", "DD", 10))

    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [(10, ["AABB@6", "BBCC@8", "CCDD@10"])]
    assert allocation.passengers_by_connections() == {2: 10}

    one_stop = allocate_passengers(plan, network, replace(SMALL, max_connections=1))
    assert one_stop.served == 0
    assert dict(one_stop.unserved) == {("AA", "DD"): 10}


def test_two_connections_use_the_tightest_first_leg() -> None:
    network = _tiny_network({("AA", "DD"): 10})
    # CC>>BB is a possible middle leg too, but no flight brings AA passengers to CC.
    plan = _plan(
        ("AA", "BB", 6), ("AA", "BB", 7), ("BB", "CC", 9), ("CC", "DD", 11), ("CC", "BB", 12)
    )
    allocation = allocate_passengers(plan, network, SMALL)
    assert _trips(allocation) == [(10, ["AABB@7", "BBCC@9", "CCDD@11"])]


def test_empty_plan_leaves_everybody_unserved(network: Network) -> None:
    allocation = allocate_passengers(DailyPlan(()), network)
    assert allocation.served == 0
    assert allocation.total_unserved == network.total_demand
    assert allocation.mean_travel_time == 0.0
    assert allocation.seat_occupancy == 0.0
    assert allocation.is_valid(network)


def test_passenger_table_follows_tab_od_numbering() -> None:
    network = _tiny_network({("AA", "BB"): 3, ("AA", "CC"): 2})
    plan = _plan(("AA", "BB", 6), ("AA", "CC", 6))
    allocation = allocate_passengers(plan, network, ProblemConfig(aircraft_capacity=2))

    rows = [
        (p.id, p.origin + p.destination, trip and trip.flights[0].id)
        for p, trip in allocation.passenger_table(network)
    ]
    assert rows == [
        ("P000001", "AABB", "V0001"),
        ("P000002", "AABB", "V0001"),
        ("P000003", "AABB", None),
        ("P000004", "AACC", "V0002"),
        ("P000005", "AACC", "V0002"),
    ]


def test_violations_catch_inconsistent_allocations() -> None:
    network = _tiny_network({("AA", "CC"): 10})
    plan = _plan(("AA", "BB", 6), ("BB", "CC", 8))
    allocation = allocate_passengers(plan, network, SMALL)
    assert allocation.violations(network, SMALL) == []

    overloaded = replace(allocation, capacity=5)
    assert "V0001: 10 passengers, capacity is 5" in overloaded.violations(network, SMALL)

    lost = replace(allocation, unserved={("AA", "CC"): 3})
    assert "AA>>CC: 10 served + 3 unserved != demand 10" in lost.violations(network, SMALL)

    wrong_load = replace(allocation, loads={"V0001": 10, "V0002": 0})
    assert "V0002: load 0 but 10 boarded" in wrong_load.violations(network, SMALL)

    missing = replace(allocation, loads={"V0001": 10})
    assert "V0002 carries passengers but is not in the plan" in missing.violations(network, SMALL)

    strict = replace(SMALL, max_connections=0, min_connection=2 * H)
    problems = allocation.violations(network, strict)
    assert any("1 connections" in problem for problem in problems)
    assert any("shorter than 120 min" in problem for problem in problems)


def _random_plan(graph: SpaceTimeGraph, seed: int) -> DailyPlan:
    """Each aircraft starts at a random airport and keeps flying random legs."""
    rng = random.Random(seed)
    routes = {}
    for aircraft in graph.network.codes:
        here, ready, legs = aircraft, graph.config.first_departure, []
        while options := graph.departures(here, ready)[:30]:
            slot = rng.choice(options)
            legs.append(slot)
            here, ready = slot.destination, slot.arrival + graph.config.min_turnaround
        routes[aircraft] = legs
    return DailyPlan.from_routes(routes)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_plans_give_consistent_allocations(
    graph: SpaceTimeGraph, network: Network, seed: int
) -> None:
    plan = _random_plan(graph, seed)
    assert plan.is_valid(network)
    allocation = allocate_passengers(plan, network)

    assert allocation.is_valid(network)
    assert allocation.served + allocation.total_unserved == network.total_demand
    assert allocation == allocate_passengers(plan, network)  # deterministic
    for group in allocation.groups:
        departures = [flight.departure for flight in group.itinerary.flights]
        assert departures == sorted(departures)
        assert all(a.destination == b.origin for a, b in pairwise(group.itinerary.flights))


def test_passenger_group(graph: SpaceTimeGraph) -> None:
    trip = Itinerary((Flight("V0001", "A001", graph.slot("SP", "RJ", 8 * H)),))
    group = PassengerGroup(trip, 3)
    assert str(group) == "   3 x SP>>RJ [V0001]"
    assert group.total_travel_time == 3 * H
    with pytest.raises(ValueError):
        PassengerGroup(trip, 0)
