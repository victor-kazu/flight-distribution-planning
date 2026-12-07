import random
from collections import Counter
from collections.abc import Sequence

import pytest

from flight_planning import (
    Chromosome,
    Evaluation,
    Individual,
    RankSelection,
    RouletteSelection,
    Route,
    Selection,
    TournamentSelection,
    elites,
    rank_population,
)


def make_individuals(fitness: Sequence[float]) -> list[Individual]:
    """Fake individuals: only the fitness matters for selection."""
    return [
        Individual(
            Chromosome((Route(f"X{index}"),)),
            Evaluation(value, value, value, value, 0, 0, 0.0, 0, 0, 0.0),
        )
        for index, value in enumerate(fitness)
    ]


STRATEGIES: list[Selection] = [
    TournamentSelection(),
    TournamentSelection(size=5),
    RouletteSelection(),
    RankSelection(),
    RankSelection(pressure=2.0),
]


def test_ranking_and_elites() -> None:
    individuals = make_individuals([0.2, 0.9, 0.5, 0.9])
    ranked = rank_population(individuals)
    assert [i.fitness for i in ranked] == [0.9, 0.9, 0.5, 0.2]
    assert ranked[0] is individuals[1], "ties keep their original order"
    assert elites(individuals, 2) == [individuals[1], individuals[3]]
    assert elites(individuals, 0) == []
    with pytest.raises(ValueError):
        elites(individuals, -1)


@pytest.mark.parametrize("strategy", STRATEGIES, ids=repr)
def test_probabilities_form_a_distribution_that_favours_the_best(strategy: Selection) -> None:
    individuals = make_individuals([0.3, 0.8, 0.1, 0.6, 0.5])
    probabilities = strategy.probabilities(individuals)
    assert sum(probabilities) == pytest.approx(1)
    by_fitness = [
        p for _, p in sorted(zip([i.fitness for i in individuals], probabilities, strict=True))
    ]
    assert by_fitness == sorted(by_fitness), "a fitter individual is never less likely"


@pytest.mark.parametrize("strategy", STRATEGIES, ids=repr)
def test_draws_follow_the_probabilities(strategy: Selection) -> None:
    individuals = make_individuals([0.3, 0.8, 0.1, 0.6, 0.5])
    draws = 20_000
    picked = Counter(id(i) for i in strategy(individuals, draws, random.Random(7)))
    for individual, probability in zip(
        individuals, strategy.probabilities(individuals), strict=True
    ):
        assert picked[id(individual)] / draws == pytest.approx(probability, abs=0.015)


def test_tournament_probabilities_match_the_formula() -> None:
    # Ascending positions 0..3 with k=2: (1, 3, 5, 7) / 16.
    individuals = make_individuals([0.4, 0.1, 0.9, 0.7])
    probabilities = TournamentSelection(size=2).probabilities(individuals)
    assert probabilities == pytest.approx([3 / 16, 1 / 16, 7 / 16, 5 / 16])
    assert TournamentSelection(size=1).probabilities(individuals) == [0.25] * 4


def test_rank_selection_ignores_the_fitness_scale() -> None:
    close = make_individuals([0.950, 0.951, 0.952])
    spread = make_individuals([0.1, 0.5, 0.9])
    rank = RankSelection(pressure=2.0)
    assert rank.probabilities(close) == pytest.approx(rank.probabilities(spread))
    assert rank.probabilities(spread) == pytest.approx([0, 1 / 3, 2 / 3])
    # The roulette barely tells close fitness values apart.
    roulette = RouletteSelection().probabilities(close)
    assert max(roulette) - min(roulette) < 0.001


def test_roulette_edge_cases() -> None:
    assert RouletteSelection().probabilities(make_individuals([0, 0])) == [0.5, 0.5]
    with pytest.raises(ValueError):
        RouletteSelection().probabilities(make_individuals([0.5, -0.1]))


def test_single_individual() -> None:
    individuals = make_individuals([0.7])
    for strategy in STRATEGIES:
        assert strategy.probabilities(individuals) == pytest.approx([1.0])
        assert strategy(individuals, 3, random.Random(0)) == individuals * 3


@pytest.mark.parametrize("strategy", STRATEGIES, ids=repr)
def test_invalid_requests_are_rejected(strategy: Selection) -> None:
    with pytest.raises(ValueError):
        strategy([], 1, random.Random(0))
    with pytest.raises(ValueError):
        strategy(make_individuals([0.5]), -1, random.Random(0))


def test_invalid_tournament_size() -> None:
    with pytest.raises(ValueError):
        TournamentSelection(size=0)


@pytest.mark.parametrize("pressure", [0.9, 2.1])
def test_invalid_rank_pressure(pressure: float) -> None:
    with pytest.raises(ValueError):
        RankSelection(pressure=pressure)


def test_selection_is_reproducible() -> None:
    individuals = make_individuals([0.3, 0.8, 0.1, 0.6, 0.5])
    for strategy in STRATEGIES:
        first = strategy(individuals, 10, random.Random(3))
        assert first == strategy(individuals, 10, random.Random(3))
