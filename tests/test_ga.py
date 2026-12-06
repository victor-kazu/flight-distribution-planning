import random

import pytest

from flight_planning import (
    GAParameters,
    GAResult,
    GenerationStats,
    GeneticAlgorithm,
    SpaceTimeGraph,
    initial_population,
)
from flight_planning.__main__ import main

SmallRun = tuple[GAResult, list[GenerationStats]]


@pytest.fixture(scope="module")
def small_run(graph: SpaceTimeGraph) -> SmallRun:
    ga = GeneticAlgorithm(graph, GAParameters(population_size=6, generations=4, seed=3))
    seen: list[GenerationStats] = []
    return ga.run(callback=seen.append), seen


def test_run_records_every_generation(small_run: SmallRun) -> None:
    result, seen = small_run
    assert result.generations == 4
    assert [stats.generation for stats in result.history] == [0, 1, 2, 3, 4]
    assert seen == result.history
    for stats in result.history:
        assert stats.worst <= stats.mean <= stats.best
        assert str(stats).startswith(f"gen {stats.generation:3d}")


def test_elitism_never_loses_the_best(small_run: SmallRun) -> None:
    result, _ = small_run
    bests = [stats.best for stats in result.history]
    assert bests == sorted(bests)
    assert result.best.fitness == bests[-1]


def test_children_are_feasible(small_run: SmallRun, graph: SpaceTimeGraph) -> None:
    result, _ = small_run
    assert result.best.chromosome.decode(graph).is_valid(graph.network, graph.config)


def test_same_seed_same_run(graph: SpaceTimeGraph) -> None:
    params = GAParameters(population_size=4, generations=2, seed=7)
    first = GeneticAlgorithm(graph, params).run()
    second = GeneticAlgorithm(graph, params).run()
    assert [s.best for s in first.history] == [s.best for s in second.history]


def test_next_generation_keeps_size_and_elites(graph: SpaceTimeGraph) -> None:
    params = GAParameters(population_size=5, elite_count=2, seed=0)
    ga = GeneticAlgorithm(graph, params)
    population = ga.evaluator.score(initial_population(graph, 5, random.Random(0)))
    offspring = ga.next_generation(population, random.Random(0))
    assert len(offspring) == 5
    ranked = sorted(population, key=lambda i: i.fitness, reverse=True)
    assert offspring[:2] == [ranked[0].chromosome, ranked[1].chromosome]


def test_patience_stops_early(graph: SpaceTimeGraph) -> None:
    params = GAParameters(
        population_size=3,
        generations=30,
        mutation_rate=0.0,
        crossover_rate=0.0,
        elite_count=1,
        patience=2,
        seed=0,
    )
    result = GeneticAlgorithm(graph, params).run()
    assert result.generations < 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"population_size": 1},
        {"generations": -1},
        {"crossover_rate": 1.1},
        {"mutation_rate": -0.1},
        {"elite_count": 30},
        {"patience": 0},
    ],
)
def test_invalid_parameters(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        GAParameters(**kwargs)  # type: ignore[arg-type]


def test_command_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--population", "4", "--generations", "1", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "gen   1" in out and "Best plan after 1 generations" in out
