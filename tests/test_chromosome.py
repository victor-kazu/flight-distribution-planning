import random

import pytest

from flight_planning import Chromosome, Leg, Network, ProblemConfig, Route, SpaceTimeGraph

H = 60


def _flights(route: Route, graph: SpaceTimeGraph) -> list[str]:
    return [str(slot) for slot in route.decode(graph)]


def test_legs_take_off_as_early_as_the_turnaround_allows(graph: SpaceTimeGraph) -> None:
    route = Route("MA", (Leg("BE"), Leg("MA")))
    assert _flights(route, graph) == ["MA>>BE 06:00-08:00", "BE>>MA 09:00-11:00"]


def test_wait_delays_the_take_off_by_whole_hours(graph: SpaceTimeGraph) -> None:
    route = Route("MA", (Leg("BE", wait=2), Leg("MA", wait=1)))
    assert _flights(route, graph) == ["MA>>BE 08:00-10:00", "BE>>MA 12:00-14:00"]
    assert str(route) == "MA > BE+2h > MA+1h"


def test_leg_to_the_current_airport_is_an_intron(graph: SpaceTimeGraph) -> None:
    route = Route("MA", (Leg("MA", wait=5), Leg("BE")))
    assert _flights(route, graph) == ["MA>>BE 06:00-08:00"]
    assert route.expressed(graph) == [False, True]


def test_legs_after_the_last_departure_are_introns(graph: SpaceTimeGraph) -> None:
    # 06:00 + 15 h = 21:00 is the last allowed take-off; anything later is dropped.
    route = Route("MA", (Leg("BE", wait=15), Leg("MA"), Leg("BE")))
    assert _flights(route, graph) == ["MA>>BE 21:00-23:00"]
    assert route.expressed(graph) == [True, False, False]
    assert Route("MA", (Leg("BE", wait=16),)).decode(graph) == []


def test_negative_wait_is_rejected() -> None:
    with pytest.raises(ValueError):
        Leg("SP", wait=-1)


def test_chromosome_decodes_to_a_plan_per_aircraft(graph: SpaceTimeGraph) -> None:
    chromosome = Chromosome(
        (Route("MA", (Leg("BE"),)), Route("SP"), Route("SP", (Leg("RJ", wait=1),)))
    )
    plan = chromosome.decode(graph)

    assert len(chromosome) == 3
    assert {
        aircraft: [str(f.slot) for f in flights] for aircraft, flights in plan.by_aircraft().items()
    } == {
        "A001": ["MA>>BE 06:00-08:00"],
        "A003": ["SP>>RJ 07:00-08:00"],
    }  # A002 stays on the ground
    assert plan.aircraft_used == 2


def test_chromosome_cannot_have_more_routes_than_aircraft(network: Network) -> None:
    graph = SpaceTimeGraph(network, ProblemConfig(fleet_size=1))
    with pytest.raises(ValueError, match="fleet has 1"):
        Chromosome((Route("SP"), Route("RJ"))).decode(graph)


@pytest.mark.parametrize("seed", range(5))
def test_any_chromosome_decodes_to_a_valid_plan(
    graph: SpaceTimeGraph, network: Network, seed: int
) -> None:
    """The point of the encoding: arbitrary genes never give an infeasible plan."""
    rng = random.Random(seed)
    codes = network.codes
    chromosome = Chromosome(
        tuple(
            Route(
                rng.choice(codes),
                tuple(Leg(rng.choice(codes), rng.randint(0, 4)) for _ in range(rng.randint(0, 12))),
            )
            for _ in range(graph.config.fleet_size)
        )
    )
    plan = chromosome.decode(graph)
    assert plan.is_valid(network)
    assert len(plan) + chromosome.intron_count(graph) == sum(len(r.legs) for r in chromosome.routes)


def test_describe_shows_genotype_and_phenotype(graph: SpaceTimeGraph) -> None:
    chromosome = Chromosome((Route("MA", (Leg("BE", wait=1),)), Route("SP")))
    assert chromosome.describe(graph, aircraft=range(2)) == (
        "A001: MA > BE+1h\n      -> MA>>BE 07:00\nA002: SP\n      -> stays on the ground"
    )
