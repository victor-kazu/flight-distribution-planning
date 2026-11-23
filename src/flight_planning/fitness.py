"""Fitness: one number that says how good a candidate daily plan is.

A genetic algorithm never looks inside a solution to decide what to keep. It only compares
**fitness** values: individuals with higher fitness are more likely to become parents and to
survive. Everything the algorithm "wants" must therefore be written into this one function.

The assignment asks to *maximise the number of passengers served, in the shortest time*, and
to *evaluate aircraft occupancy*. The fitness combines three scores, each between 0 and 1
(higher is better):

* **service** ``S = served / demand`` - share of the TAB_OD passengers who get a trip;
* **time efficiency** ``T = ideal / actual`` - total direct-flight time of the served
  passengers divided by their actual total travel time. A direct flight scores 1; a trip with
  connections takes longer and scores less. ``T`` can only reach 1 if everybody flies direct;
* **occupancy** ``O`` - share of the seats offered by the plan that are taken. Flights that
  carry almost nobody lower it, which pushes the search to spend aircraft where the demand is.

They are combined in a **weighted sum** ``F = w_S S + w_T T + w_O O``, with weights that add
up to 1, so ``F`` is also between 0 and 1. The default weights (0.80, 0.15, 0.05) make service
dominant: removing a flight only pays off if it carries fewer than about six passengers who
cannot travel any other way, so the algorithm will not trade passengers for full aircraft.

Evaluating one individual means decoding it into a :class:`~flight_planning.plan.DailyPlan`
and running :func:`~flight_planning.allocation.allocate_passengers` (about 20 ms).
:class:`FitnessEvaluator` caches the results, because elitism carries the same chromosomes from
one generation to the next.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from flight_planning.allocation import PassengerAllocation, allocate_passengers
from flight_planning.chromosome import Chromosome
from flight_planning.config import MINUTES_PER_HOUR
from flight_planning.network import Network
from flight_planning.plan import DailyPlan
from flight_planning.space_time import SpaceTimeGraph


@dataclass(frozen=True, slots=True)
class FitnessWeights:
    """Relative importance of each score in the fitness. Must be non-negative and add up to 1.

    Attributes:
        service: Weight of the share of passengers served.
        travel_time: Weight of the time efficiency (direct-flight time / actual travel time).
        occupancy: Weight of the seat occupancy.
    """

    service: float = 0.80
    travel_time: float = 0.15
    occupancy: float = 0.05

    def __post_init__(self) -> None:
        weights = (self.service, self.travel_time, self.occupancy)
        if any(weight < 0 for weight in weights):
            raise ValueError("fitness weights must be non-negative")
        if not math.isclose(sum(weights), 1.0):
            raise ValueError(f"fitness weights must add up to 1, got {sum(weights)}")


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Fitness of one individual together with the numbers it was computed from.

    The extra fields are not used by the algorithm itself; they feed the experiment logs and
    the charts the assignment asks for (passengers served, travel time, occupancy, flight
    time of the aircraft).

    Attributes:
        fitness: Weighted sum of the three scores, between 0 and 1.
        service: Share of the demand served (``S``).
        time_efficiency: Ideal over actual travel time of the served passengers (``T``).
        occupancy: Share of the offered seats that are taken (``O``).
        served: Passengers with a trip.
        unserved: Passengers left behind.
        mean_travel_time: Average travel time of a served passenger, in minutes.
        flights: Number of flights in the plan.
        aircraft_used: Aircraft that fly at least once.
        flight_hours: Total flight time of all aircraft, in hours.
        by_connections: Served passengers by number of connections (0 = direct).
    """

    fitness: float
    service: float
    time_efficiency: float
    occupancy: float
    served: int
    unserved: int
    mean_travel_time: float
    flights: int
    aircraft_used: int
    flight_hours: float
    by_connections: Mapping[int, int] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def of(
        cls,
        plan: DailyPlan,
        allocation: PassengerAllocation,
        network: Network,
        weights: FitnessWeights | None = None,
    ) -> Evaluation:
        """Score a plan from its passenger allocation."""
        weights = weights or FitnessWeights()
        demand = network.total_demand
        service = allocation.served / demand if demand else 0.0
        ideal = sum(group.size * network.flight_time(*group.pair) for group in allocation.groups)
        actual = allocation.total_travel_time
        time_efficiency = ideal / actual if actual else 0.0
        occupancy = allocation.seat_occupancy
        fitness = (
            weights.service * service
            + weights.travel_time * time_efficiency
            + weights.occupancy * occupancy
        )
        return cls(
            fitness=fitness,
            service=service,
            time_efficiency=time_efficiency,
            occupancy=occupancy,
            served=allocation.served,
            unserved=allocation.total_unserved,
            mean_travel_time=allocation.mean_travel_time,
            flights=len(plan),
            aircraft_used=plan.aircraft_used,
            flight_hours=plan.total_flight_time / MINUTES_PER_HOUR,
            by_connections=MappingProxyType(allocation.passengers_by_connections()),
        )

    def __str__(self) -> str:
        return (
            f"F={self.fitness:.4f} (S={self.service:.2%}, T={self.time_efficiency:.2%}, "
            f"O={self.occupancy:.2%}) served={self.served:,} flights={self.flights:,} "
            f"mean trip={self.mean_travel_time:.0f} min"
        )


@dataclass(frozen=True, slots=True)
class Individual:
    """A chromosome together with its evaluation: a member of a scored population."""

    chromosome: Chromosome
    evaluation: Evaluation

    @property
    def fitness(self) -> float:
        return self.evaluation.fitness


class FitnessEvaluator:
    """Decodes chromosomes, allocates the passengers and scores the result, with a cache.

    Args:
        graph: The space-time graph; its network and config are used for the allocation.
        weights: Weights of the fitness scores.
        cache_size: Most evaluations kept in memory (least recently used ones are dropped);
            0 disables the cache.
    """

    def __init__(
        self,
        graph: SpaceTimeGraph,
        weights: FitnessWeights | None = None,
        *,
        cache_size: int = 1024,
    ) -> None:
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        self.graph = graph
        self.weights = weights or FitnessWeights()
        self.cache_size = cache_size
        self._cache: OrderedDict[Chromosome, Evaluation] = OrderedDict()
        self.evaluations = 0
        """How many chromosomes were actually decoded and allocated (cache misses)."""
        self.cache_hits = 0

    def evaluate(self, chromosome: Chromosome) -> Evaluation:
        """The evaluation of one chromosome, from the cache when possible."""
        cached = self._cache.get(chromosome)
        if cached is not None:
            self.cache_hits += 1
            self._cache.move_to_end(chromosome)
            return cached

        plan = chromosome.decode(self.graph)
        allocation = allocate_passengers(plan, self.graph.network, self.graph.config)
        evaluation = Evaluation.of(plan, allocation, self.graph.network, self.weights)
        self.evaluations += 1
        if self.cache_size:
            self._cache[chromosome] = evaluation
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return evaluation

    def __call__(self, chromosome: Chromosome) -> Evaluation:
        return self.evaluate(chromosome)

    def score(self, population: Iterable[Chromosome]) -> list[Individual]:
        """Evaluate every chromosome of a population, keeping their order."""
        return [Individual(chromosome, self.evaluate(chromosome)) for chromosome in population]
