"""The initial population: random chromosomes the genetic algorithm starts from.

A genetic algorithm needs a first generation that is **diverse** (so crossover has varied
material to combine) and **not hopeless** (so the search does not waste its first generations
on nonsense). This module mixes two ways of drawing routes:

* **uniform** - every airport is an equally likely start and next destination. Pure
  exploration: it knows nothing about the demand.
* **demand-guided** - the start airport is drawn in proportion to the passengers leaving it,
  and the next destination in proportion to the demand from the current airport to it
  (one row of TAB_OD). Busy routes such as SP-RJ get more flights from the start.

In both cases the waiting time before each leg is usually zero (aircraft that fly more carry
more passengers) but sometimes one or more hours, so departures spread over the day. A route
keeps getting legs until the next take-off would fall after the last departure time, so the
initial chromosomes have no introns.

All randomness comes from a :class:`random.Random` passed in by the caller, so a seed
reproduces the same population.
"""

from __future__ import annotations

import random

from flight_planning.chromosome import Chromosome, Leg, Route
from flight_planning.config import MINUTES_PER_HOUR
from flight_planning.space_time import SpaceTimeGraph


class RouteSampler:
    """Draws random aircraft routes, either uniformly or guided by the demand.

    Args:
        graph: The space-time graph (airports, flight times and departure window).
        guided: Weight start airports and destinations by TAB_OD instead of uniformly.
        wait_probability: Chance that a leg waits extra hours on the ground.
        max_wait: Largest extra wait drawn, in hours (uniform between 1 and ``max_wait``).
    """

    def __init__(
        self,
        graph: SpaceTimeGraph,
        *,
        guided: bool = False,
        wait_probability: float = 0.25,
        max_wait: int = 3,
    ) -> None:
        if not 0 <= wait_probability <= 1:
            raise ValueError("wait_probability must be between 0 and 1")
        if max_wait < 1:
            raise ValueError("max_wait must be at least 1")
        self.graph = graph
        self.guided = guided
        self.wait_probability = wait_probability
        self.max_wait = max_wait

        network = graph.network
        codes = network.codes
        self._codes = codes
        self._destinations = {here: [code for code in codes if code != here] for here in codes}
        if guided:
            # A floor of one passenger keeps every route possible, even with zero demand.
            self._start_weights = [
                sum(network.demand(code, other) for other in codes) + 1 for code in codes
            ]
            self._destination_weights = {
                here: [network.demand(here, there) + 1 for there in self._destinations[here]]
                for here in codes
            }

    def start(self, rng: random.Random) -> str:
        if self.guided:
            return rng.choices(self._codes, self._start_weights)[0]
        return rng.choice(self._codes)

    def destination(self, here: str, rng: random.Random) -> str:
        if self.guided:
            return rng.choices(self._destinations[here], self._destination_weights[here])[0]
        return rng.choice(self._destinations[here])

    def wait(self, rng: random.Random) -> int:
        if rng.random() < self.wait_probability:
            return rng.randint(1, self.max_wait)
        return 0

    def route(self, rng: random.Random) -> Route:
        """A random route that fills the aircraft's day, with every leg expressed."""
        start = self.start(rng)
        return Route(start, self.legs_from(start, self.graph.config.first_departure, rng))

    def legs_from(self, here: str, ready: int, rng: random.Random) -> tuple[Leg, ...]:
        """Random legs for an aircraft at ``here``, ready at ``ready``, until the day is over.

        Used to draw whole routes and, by the mutation operators, to refill the end of a day.
        """
        config = self.graph.config
        network = self.graph.network
        legs = []
        while True:
            leg = Leg(self.destination(here, rng), self.wait(rng))
            departure = ready + leg.wait * MINUTES_PER_HOUR
            if departure > config.last_departure:
                break
            legs.append(leg)
            arrival = departure + network.flight_time(here, leg.destination)
            here, ready = leg.destination, arrival + config.min_turnaround
        return tuple(legs)

    def chromosome(self, rng: random.Random) -> Chromosome:
        """One route for every aircraft of the fleet."""
        return Chromosome(tuple(self.route(rng) for _ in range(self.graph.config.fleet_size)))


def initial_population(
    graph: SpaceTimeGraph,
    size: int,
    rng: random.Random,
    *,
    guided_fraction: float = 0.5,
) -> list[Chromosome]:
    """Generate the first generation of the genetic algorithm.

    Args:
        graph: The space-time graph.
        size: Number of individuals.
        rng: Source of randomness; seed it to reproduce a run.
        guided_fraction: Share of individuals drawn with the demand-guided sampler; the rest
            are uniform. Guided individuals come first.
    """
    if size < 1:
        raise ValueError("population size must be at least 1")
    if not 0 <= guided_fraction <= 1:
        raise ValueError("guided_fraction must be between 0 and 1")
    guided_count = round(size * guided_fraction)
    guided, uniform = RouteSampler(graph, guided=True), RouteSampler(graph)
    return [guided.chromosome(rng) for _ in range(guided_count)] + [
        uniform.chromosome(rng) for _ in range(size - guided_count)
    ]
