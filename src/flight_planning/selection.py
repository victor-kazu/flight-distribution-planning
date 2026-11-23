"""Selection: which individuals become parents of the next generation, and which survive.

Selection is where fitness turns into evolution. It must favour good individuals (otherwise
the search is a random walk) without letting the best one take over the population at once
(otherwise diversity collapses and the search gets stuck in the first good plan it finds).
How strongly it favours the best is called the **selection pressure**.

Three classic strategies are implemented, all drawing *with replacement* (a good individual can
be a parent several times):

* :class:`TournamentSelection` - pick ``size`` individuals at random and keep the best. The
  pressure grows with ``size`` and does not depend on the fitness *values*, only on their
  order. This is the default.
* :class:`RouletteSelection` - each individual gets a slice of a roulette wheel proportional to
  its fitness. Simple, but in this problem fitness values sit close together (the initial
  population spans roughly 0.83-0.98), so the wheel is almost uniform: the best individual
  gets only about 1.1 expected copies, against 2.9 with a tournament of size 3.
* :class:`RankSelection` - like the roulette, but slices depend on the *position* in the
  ranking (linear ranking). ``pressure`` is the expected number of copies of the best
  individual, between 1 (no pressure) and 2.

Every strategy can also report its :meth:`~Selection.probabilities`, the chance of each
individual being picked in one draw, which makes the strategies easy to compare.

**Elitism** (:func:`elites`) is the other half: the best few individuals are copied unchanged
into the next generation, so the best plan found so far is never lost.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from flight_planning.fitness import Individual


def rank_population(individuals: Sequence[Individual]) -> list[Individual]:
    """The individuals sorted from best to worst fitness (ties keep their original order)."""
    return sorted(individuals, key=lambda individual: individual.fitness, reverse=True)


def elites(individuals: Sequence[Individual], count: int) -> list[Individual]:
    """The ``count`` best individuals, best first: they pass unchanged to the next generation."""
    if count < 0:
        raise ValueError("elite count must be non-negative")
    return rank_population(individuals)[:count]


class Selection(Protocol):
    """A parent-selection strategy."""

    def __call__(
        self, individuals: Sequence[Individual], count: int, rng: random.Random
    ) -> list[Individual]:
        """Draw ``count`` parents, with replacement."""
        ...

    def probabilities(self, individuals: Sequence[Individual]) -> list[float]:
        """Chance of each individual (in the given order) being picked in a single draw."""
        ...


def _check(individuals: Sequence[Individual], count: int) -> None:
    if not individuals:
        raise ValueError("cannot select from an empty population")
    if count < 0:
        raise ValueError("count must be non-negative")


def _ascending_positions(individuals: Sequence[Individual]) -> list[int]:
    """Position of each individual in the ranking from worst (0) to best (n - 1).

    Ties are ordered as in :func:`rank_population`: the earlier individual counts as better.
    """
    order = sorted(
        range(len(individuals)), key=lambda index: individuals[index].fitness, reverse=True
    )
    positions = [0] * len(individuals)
    for rank, index in enumerate(order):
        positions[index] = len(individuals) - 1 - rank
    return positions


@dataclass(frozen=True, slots=True)
class TournamentSelection:
    """Pick ``size`` individuals uniformly at random and keep the fittest; repeat.

    With ``size=1`` it is a uniform random choice; the larger ``size``, the stronger the
    pressure. Only the ranking matters, so rescaling the fitness changes nothing.
    """

    size: int = 3

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("tournament size must be at least 1")

    def __call__(
        self, individuals: Sequence[Individual], count: int, rng: random.Random
    ) -> list[Individual]:
        _check(individuals, count)
        ranked = rank_population(individuals)
        # The winner of a tournament is the contestant ranked highest, i.e. the lowest index.
        return [
            ranked[min(rng.randrange(len(ranked)) for _ in range(self.size))] for _ in range(count)
        ]

    def probabilities(self, individuals: Sequence[Individual]) -> list[float]:
        # The individual at ascending position j (0 = worst) wins when every contestant is
        # at position <= j and at least one is exactly j: ((j+1)^k - j^k) / n^k.
        n, k = len(individuals), self.size
        return [((j + 1) ** k - j**k) / n**k for j in _ascending_positions(individuals)]


@dataclass(frozen=True, slots=True)
class RouletteSelection:
    """Fitness-proportional selection: P(i) = f_i / sum(f). Uniform if every fitness is 0."""

    def __call__(
        self, individuals: Sequence[Individual], count: int, rng: random.Random
    ) -> list[Individual]:
        _check(individuals, count)
        return rng.choices(individuals, weights=self.probabilities(individuals), k=count)

    def probabilities(self, individuals: Sequence[Individual]) -> list[float]:
        fitness = [individual.fitness for individual in individuals]
        if any(value < 0 for value in fitness):
            raise ValueError("roulette selection needs non-negative fitness values")
        total = sum(fitness)
        if not total:
            return [1 / len(individuals)] * len(individuals)
        return [value / total for value in fitness]


@dataclass(frozen=True, slots=True)
class RankSelection:
    """Linear ranking: the slice of the wheel depends on the rank, not on the fitness value.

    The worst individual gets ``(2 - pressure) / n`` and the best ``pressure / n``, with the
    others in between on a straight line. ``pressure`` is the expected number of copies of
    the best individual in ``n`` draws.
    """

    pressure: float = 1.5

    def __post_init__(self) -> None:
        if not 1 <= self.pressure <= 2:
            raise ValueError("rank selection pressure must be between 1 and 2")

    def __call__(
        self, individuals: Sequence[Individual], count: int, rng: random.Random
    ) -> list[Individual]:
        _check(individuals, count)
        return rng.choices(individuals, weights=self.probabilities(individuals), k=count)

    def probabilities(self, individuals: Sequence[Individual]) -> list[float]:
        n, s = len(individuals), self.pressure
        if n == 1:
            return [1.0]
        return [(2 - s + 2 * (s - 1) * j / (n - 1)) / n for j in _ascending_positions(individuals)]
