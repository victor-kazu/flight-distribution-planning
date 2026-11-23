import pytest

from flight_planning import DailyPlan, Flight, Network, ProblemConfig, SpaceTimeGraph
from flight_planning.space_time import FlightSlot


@pytest.fixture
def plan(graph: SpaceTimeGraph) -> DailyPlan:
    # Example from the assignment's TAB_MV: A1 flies MA>>BE 06:00 then BE>>SA 10:00.
    return DailyPlan.from_routes(
        {
            "A002": [graph.slot("MA", "RE", 8 * 60), graph.slot("RE", "SP", 12 * 60)],
            "A001": [graph.slot("MA", "BE", 6 * 60), graph.slot("BE", "SA", 10 * 60)],
        }
    )


def test_flights_are_numbered_by_departure(plan: DailyPlan) -> None:
    assert [str(f) for f in plan.flights] == [
        "V0001 [A001] MA>>BE 06:00-08:00",
        "V0002 [A002] MA>>RE 08:00-11:00",
        "V0003 [A001] BE>>SA 10:00-13:00",
        "V0004 [A002] RE>>SP 12:00-15:00",
    ]


def test_views(plan: DailyPlan) -> None:
    assert len(plan) == 4
    assert plan.aircraft_used == 2
    assert plan.total_flight_time == 120 + 180 + 180 + 180
    assert {a: [f.id for f in fs] for a, fs in plan.by_aircraft().items()} == {
        "A001": ["V0001", "V0003"],
        "A002": ["V0002", "V0004"],
    }
    assert [f.id for f in plan.flight_map()["MA", "BE", 6 * 60]] == ["V0001"]


def test_valid_plan(plan: DailyPlan, network: Network) -> None:
    assert plan.violations(network) == []
    assert plan.is_valid(network)


def test_route_must_be_continuous(graph: SpaceTimeGraph, network: Network) -> None:
    plan = DailyPlan.from_routes(
        {"A001": [graph.slot("MA", "BE", 6 * 60), graph.slot("RJ", "SP", 12 * 60)]}
    )
    assert plan.violations(network) == ["A001: lands at BE (V0001) but next leaves RJ (V0002)"]


def test_turnaround_is_enforced(graph: SpaceTimeGraph, network: Network) -> None:
    plan = DailyPlan.from_routes(
        {"A001": [graph.slot("SP", "RJ", 6 * 60), graph.slot("RJ", "SP", 7 * 60)]}
    )
    assert "only 0 min on the ground" in plan.violations(network)[0]
    assert plan.is_valid(network, ProblemConfig(min_turnaround=0))


def test_fleet_size_is_enforced(graph: SpaceTimeGraph, network: Network) -> None:
    routes = {f"A{i}": [graph.slot("SP", "RJ", 6 * 60)] for i in range(3)}
    plan = DailyPlan.from_routes(routes)
    assert plan.violations(network, ProblemConfig(fleet_size=2)) == ["3 aircraft used, fleet has 2"]


@pytest.mark.parametrize(
    ("slot", "message"),
    [
        (FlightSlot(6 * 60, "SP", "XX", 7 * 60), "unknown airport"),
        (FlightSlot(6 * 60, "SP", "SP", 7 * 60), "both SP"),
        (FlightSlot(5 * 60, "SP", "RJ", 6 * 60), "05:00 not allowed"),
        (FlightSlot(6 * 60, "SP", "RJ", 8 * 60), "TAB_TV says 60 min"),
    ],
)
def test_invalid_flights_are_reported(slot: FlightSlot, message: str, network: Network) -> None:
    plan = DailyPlan((Flight("V1", "A001", slot),))
    assert message in plan.violations(network)[0]


def test_duplicate_flight_ids_are_rejected(graph: SpaceTimeGraph) -> None:
    flight = Flight("V1", "A001", graph.slot("SP", "RJ", 6 * 60))
    with pytest.raises(ValueError):
        DailyPlan((flight, flight))
