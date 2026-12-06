import random

import pytest

from flight_planning import (
    Chromosome,
    Leg,
    Mutation,
    OnePointCrossover,
    Route,
    RouteSampler,
    SpaceTimeGraph,
    UniformCrossover,
    initial_population,
    repair,
)
from flight_planning.operators import (
    DEFAULT_ROUTE_MUTATIONS,
    change_destination,
    change_start,
    regrow_tail,
    shift_wait,
)


@pytest.fixture(scope="module")
def parents(graph: SpaceTimeGraph) -> list[Chromosome]:
    return initial_population(graph, 2, random.Random(1))


@pytest.mark.parametrize("crossover", [UniformCrossover(), OnePointCrossover()])
def test_crossover_children_hold_exactly_the_parents_genes(
    parents: list[Chromosome], crossover: UniformCrossover | OnePointCrossover
) -> None:
    a, b = parents
    child1, child2 = crossover(a, b, random.Random(0))
    assert len(child1) == len(child2) == len(a)
    for gene_a, gene_b, gene1, gene2 in zip(
        a.routes, b.routes, child1.routes, child2.routes, strict=True
    ):
        assert {gene1, gene2} == {gene_a, gene_b} or (gene1 == gene2 == gene_a == gene_b)
    assert child1 != a and child1 != b  # both parents contributed


def test_uniform_crossover_extremes(parents: list[Chromosome]) -> None:
    a, b = parents
    assert UniformCrossover(0.0)(a, b, random.Random(0)) == (a, b)
    assert UniformCrossover(1.0)(a, b, random.Random(0)) == (b, a)
    with pytest.raises(ValueError):
        UniformCrossover(1.5)


def test_crossover_rejects_different_lengths(parents: list[Chromosome]) -> None:
    short = Chromosome(parents[0].routes[:10])
    for crossover in (UniformCrossover(), OnePointCrossover()):
        with pytest.raises(ValueError):
            crossover(parents[0], short, random.Random(0))


def test_one_point_crossover_with_a_single_gene(parents: list[Chromosome]) -> None:
    a, b = Chromosome(parents[0].routes[:1]), Chromosome(parents[1].routes[:1])
    assert OnePointCrossover()(a, b, random.Random(0)) == (a, b)


def test_repair_drops_introns_and_fills_the_day(graph: SpaceTimeGraph) -> None:
    sampler = RouteSampler(graph)
    # Second leg goes nowhere (intron); the day ends at the third leg after a long wait.
    route = Route("SP", (Leg("RJ"), Leg("RJ"), Leg("BH", wait=20)))
    assert route.expressed(graph) == [True, False, False]
    repaired = repair(route, graph, sampler, random.Random(0))
    assert all(repaired.expressed(graph))
    assert repaired.decode(graph)[0] == route.decode(graph)[0]
    last = repaired.decode(graph)[-1]
    assert last.arrival + graph.config.min_turnaround + sampler.max_wait * 60 > (
        graph.config.last_departure
    )


@pytest.mark.parametrize("operator", DEFAULT_ROUTE_MUTATIONS)
def test_route_mutations_give_valid_full_routes(graph: SpaceTimeGraph, operator: object) -> None:
    mutation = Mutation(graph, rate=1.0, operators=(operator,))  # type: ignore[arg-type]
    rng = random.Random(0)
    sampler = RouteSampler(graph, guided=True)
    changed = 0
    for _ in range(50):
        route = sampler.route(rng)
        mutated = mutation.mutate_route(route, rng)
        assert all(mutated.expressed(graph))
        assert mutated.decode(graph)
        changed += mutated != route
    assert changed > 25


def test_mutations_handle_empty_routes(graph: SpaceTimeGraph) -> None:
    sampler = RouteSampler(graph)
    empty = Route("SP")
    for operator in (change_destination, shift_wait, regrow_tail, change_start):
        assert isinstance(operator(empty, graph, sampler, random.Random(0)), Route)


def test_shift_wait_never_goes_negative(graph: SpaceTimeGraph) -> None:
    sampler = RouteSampler(graph)
    route = Route("SP", (Leg("RJ"),))
    for seed in range(20):
        assert shift_wait(route, graph, sampler, random.Random(seed)).legs[0].wait == 1


def test_mutation_rate(graph: SpaceTimeGraph, parents: list[Chromosome]) -> None:
    rng = random.Random(0)
    assert Mutation(graph, rate=0.0)(parents[0], rng) is parents[0]
    mutated = Mutation(graph, rate=0.05)(parents[0], rng)
    differing = sum(a != b for a, b in zip(parents[0].routes, mutated.routes, strict=True))
    assert 5 <= differing <= 40  # about 20 of 400
    assert mutated.decode(graph).is_valid(graph.network, graph.config)


def test_mutation_validation(graph: SpaceTimeGraph) -> None:
    with pytest.raises(ValueError):
        Mutation(graph, rate=-0.1)
    with pytest.raises(ValueError):
        Mutation(graph, operators=())
