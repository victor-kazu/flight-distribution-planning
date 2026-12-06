"""The evolutionary loop: putting population, fitness, selection and operators together.

A **generational genetic algorithm with elitism** repeats the same cycle:

1. **evaluate** every individual (decode the plan, allocate passengers, compute the fitness);
2. copy the ``elite_count`` best individuals unchanged into the next generation (**elitism**:
   the best plan found so far can never be lost);
3. fill the rest of the next generation with children:

   a. pick two parents by **selection** (tournament by default);
   b. with probability ``crossover_rate`` (``pc``) **recombine** them into two children,
      otherwise the children are copies of the parents;
   c. **mutate** each child, gene by gene, with probability ``mutation_rate`` (``pm``);

4. stop after ``generations`` cycles, or earlier when the best fitness has not improved for
   ``patience`` generations.

:class:`GeneticAlgorithm` records the best, mean and worst fitness of every generation (the
convergence curve the report needs) and returns the best individual found.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from flight_planning.chromosome import Chromosome
from flight_planning.fitness import Evaluation, FitnessEvaluator, FitnessWeights, Individual
from flight_planning.operators import Crossover, Mutation, UniformCrossover
from flight_planning.population import initial_population
from flight_planning.selection import Selection, TournamentSelection, elites, rank_population
from flight_planning.space_time import SpaceTimeGraph


@dataclass(frozen=True, slots=True)
class GAParameters:
    """The knobs of the genetic algorithm.

    Attributes:
        population_size: Individuals per generation (``N``).
        generations: Most generations to run.
        crossover_rate: Chance that a pair of parents is recombined (``pc``).
        mutation_rate: Chance that each gene (aircraft route) of a child is mutated (``pm``).
        elite_count: Best individuals copied unchanged to the next generation.
        tournament_size: Contestants per tournament (``k``).
        guided_fraction: Share of the initial population drawn guided by the demand.
        patience: Stop when the best fitness has not improved for this many generations
            (``None`` runs every generation).
        seed: Seed of the random number generator, for reproducible runs.
    """

    population_size: int = 30
    generations: int = 50
    crossover_rate: float = 0.9
    mutation_rate: float = 0.01
    elite_count: int = 2
    tournament_size: int = 3
    guided_fraction: float = 0.5
    patience: int | None = None
    seed: int | None = 0

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.generations < 0:
            raise ValueError("generations must be non-negative")
        for name in ("crossover_rate", "mutation_rate", "guided_fraction"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be between 0 and population_size - 1")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be at least 1")


@dataclass(frozen=True, slots=True)
class GenerationStats:
    """Summary of one generation, for logs and convergence plots."""

    generation: int
    best: float
    mean: float
    worst: float
    best_evaluation: Evaluation
    evaluations: int
    """Chromosomes decoded and scored so far (cache misses), cumulative."""
    elapsed: float
    """Seconds since the start of the run."""

    def __str__(self) -> str:
        return (
            f"gen {self.generation:3d}  best={self.best:.5f}  mean={self.mean:.5f}  "
            f"worst={self.worst:.5f}  served={self.best_evaluation.served:,}  "
            f"({self.elapsed:.1f}s)"
        )


@dataclass(slots=True)
class GAResult:
    """What a run returns: the best individual and the history of every generation."""

    best: Individual
    history: list[GenerationStats] = field(default_factory=list)

    @property
    def generations(self) -> int:
        """Generations run after the initial one."""
        return len(self.history) - 1


Callback = Callable[[GenerationStats], None]


class GeneticAlgorithm:
    """A generational GA with elitism for the flight-planning problem.

    Args:
        graph: The space-time graph.
        parameters: Population size, rates and stopping rule.
        weights: Fitness weights.
        selection: Parent selection; tournament of ``parameters.tournament_size`` by default.
        crossover: Recombination operator; uniform crossover by aircraft by default.
        mutation: Mutation operator; :class:`Mutation` with ``parameters.mutation_rate``.
    """

    def __init__(
        self,
        graph: SpaceTimeGraph,
        parameters: GAParameters | None = None,
        *,
        weights: FitnessWeights | None = None,
        selection: Selection | None = None,
        crossover: Crossover | None = None,
        mutation: Callable[[Chromosome, random.Random], Chromosome] | None = None,
    ) -> None:
        self.graph = graph
        self.parameters = parameters or GAParameters()
        self.evaluator = FitnessEvaluator(
            graph, weights, cache_size=4 * self.parameters.population_size
        )
        self.selection = selection or TournamentSelection(self.parameters.tournament_size)
        self.crossover = crossover or UniformCrossover()
        self.mutation = mutation or Mutation(graph, rate=self.parameters.mutation_rate)

    def next_generation(self, population: list[Individual], rng: random.Random) -> list[Chromosome]:
        """Elites plus children made by selection, crossover and mutation."""
        size = self.parameters.population_size
        offspring = [
            individual.chromosome for individual in elites(population, self.parameters.elite_count)
        ]
        while len(offspring) < size:
            mother, father = self.selection(population, 2, rng)
            if rng.random() < self.parameters.crossover_rate:
                children = self.crossover(mother.chromosome, father.chromosome, rng)
            else:
                children = (mother.chromosome, father.chromosome)
            for child in children:
                if len(offspring) < size:
                    offspring.append(self.mutation(child, rng))
        return offspring

    def run(
        self,
        initial: list[Chromosome] | None = None,
        callback: Callback | None = None,
    ) -> GAResult:
        """Evolve the population and return the best individual and the history.

        Args:
            initial: Starting chromosomes; drawn with
                :func:`~flight_planning.population.initial_population` if omitted.
            callback: Called with the statistics of every generation (e.g. to print progress).
        """
        params = self.parameters
        rng = random.Random(params.seed)
        start = time.perf_counter()
        chromosomes = (
            initial
            if initial is not None
            else initial_population(
                self.graph, params.population_size, rng, guided_fraction=params.guided_fraction
            )
        )
        population = self.evaluator.score(chromosomes)
        best = rank_population(population)[0]
        result = GAResult(best)
        stale = 0

        for generation in range(params.generations + 1):
            if generation:
                population = self.evaluator.score(self.next_generation(population, rng))
            stats = self._stats(generation, population, start)
            result.history.append(stats)
            if callback:
                callback(stats)
            leader = rank_population(population)[0]
            if leader.fitness > best.fitness:
                best, stale = leader, 0
            elif generation:
                stale += 1
            result.best = best
            if params.patience is not None and stale >= params.patience:
                break
        return result

    def _stats(
        self, generation: int, population: list[Individual], start: float
    ) -> GenerationStats:
        fitness = [individual.fitness for individual in population]
        leader = rank_population(population)[0]
        return GenerationStats(
            generation=generation,
            best=max(fitness),
            mean=statistics.fmean(fitness),
            worst=min(fitness),
            best_evaluation=leader.evaluation,
            evaluations=self.evaluator.evaluations,
            elapsed=time.perf_counter() - start,
        )
