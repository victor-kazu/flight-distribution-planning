import random
from collections import Counter

import pytest

from flight_planning import (
    Network,
    ProblemConfig,
    RouteSampler,
    SpaceTimeGraph,
    initial_population,
)


@pytest.mark.parametrize("guided", [False, True])
def test_sampled_routes_fill_the_day_without_introns(graph: SpaceTimeGraph, guided: bool) -> None:
    sampler = RouteSampler(graph, guided=guided)
    rng = random.Random(0)
    for _ in range(200):
        route = sampler.route(rng)
        assert all(route.expressed(graph))
        slots = route.decode(graph)
        assert slots, "every sampled aircraft flies at least once"
        # The sampler stops only when the next take-off, even with the longest wait it could
        # draw, falls after the last departure: the day is used up.
        ready = slots[-1].arrival + graph.config.min_turnaround
        assert ready + sampler.max_wait * 60 > graph.config.last_departure


def test_guided_sampler_follows_the_demand(graph: SpaceTimeGraph, network: Network) -> None:
    rng = random.Random(0)
    guided = Counter(RouteSampler(graph, guided=True).start(rng) for _ in range(5000))
    uniform = Counter(RouteSampler(graph).start(rng) for _ in range(5000))
    assert guided.most_common(1)[0][0] == "SP"  # most passengers leave from Sao Paulo
    assert guided["SP"] > 1.5 * uniform["SP"]  # 15% of the demand vs 1 in 14
    destinations = Counter(
        RouteSampler(graph, guided=True).destination("RJ", rng) for _ in range(2000)
    )
    assert destinations.most_common(1)[0][0] == "SP"


def test_without_waits_every_leg_leaves_on_time(graph: SpaceTimeGraph) -> None:
    sampler = RouteSampler(graph, wait_probability=0)
    route = sampler.route(random.Random(3))
    assert all(leg.wait == 0 for leg in route.legs)


@pytest.mark.parametrize(
    "kwargs", [{"wait_probability": -0.1}, {"wait_probability": 1.5}, {"max_wait": 0}]
)
def test_invalid_sampler_settings_are_rejected(
    graph: SpaceTimeGraph, kwargs: dict[str, float]
) -> None:
    with pytest.raises(ValueError):
        RouteSampler(graph, **kwargs)  # type: ignore[arg-type]


def test_initial_population(network: Network) -> None:
    graph = SpaceTimeGraph(network, ProblemConfig(fleet_size=20))
    population = initial_population(graph, 6, random.Random(42), guided_fraction=0.5)

    assert len(population) == 6
    assert all(len(chromosome) == 20 for chromosome in population)
    assert len(set(population)) == 6, "individuals should differ"
    assert all(chromosome.decode(graph).is_valid(network) for chromosome in population)
    assert population == initial_population(graph, 6, random.Random(42)), "seed reproduces it"


@pytest.mark.parametrize("kwargs", [{"size": 0}, {"size": 4, "guided_fraction": 2.0}])
def test_invalid_population_settings_are_rejected(
    graph: SpaceTimeGraph, kwargs: dict[str, float]
) -> None:
    with pytest.raises(ValueError):
        initial_population(graph, rng=random.Random(0), **kwargs)  # type: ignore[arg-type]
