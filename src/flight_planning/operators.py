"""Variation operators: how new candidate plans are made from existing ones.

Selection (stage 4) decides *who* reproduces; the operators here decide *what the children look
like*. A genetic algorithm needs two kinds:

* **crossover** (recombination) mixes two parents, so good parts found by different
  individuals can end up in the same child. It *exploits* what the population already knows;
* **mutation** makes small random changes to one individual. It *explores*: it brings back
  material that the population lost or never had, and keeps the search from stalling.

Both work gene by gene, and a gene is the whole day of one aircraft (a :class:`Route`). This is
what keeps every child feasible:

* :class:`UniformCrossover` gives each aircraft the complete route of one parent or the other,
  so a route is never cut in the middle and stays continuous in space and time;
* :class:`OnePointCrossover` does the same with one cut point on the list of aircraft;
* the mutations change one route at a time and then :func:`repair` it: legs that the decoder
  would ignore (introns) are dropped and the end of the day is filled again with new legs, so
  a mutated aircraft does not stand idle in the evening.

Every operator takes a :class:`random.Random`, so a seeded run is reproducible.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from flight_planning.chromosome import Chromosome, Leg, Route
from flight_planning.population import RouteSampler
from flight_planning.space_time import SpaceTimeGraph

# --------------------------------------------------------------------------------------------
# Crossover
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UniformCrossover:
    """For every aircraft, child 1 takes the route of parent A or B by a coin flip.

    Child 2 gets the complementary choice, so no gene is lost: together the two children hold
    exactly the genes of the two parents. ``swap_probability`` is the chance that a gene comes
    from the *other* parent (0.5 is the classic uniform crossover).
    """

    swap_probability: float = 0.5

    def __post_init__(self) -> None:
        if not 0 <= self.swap_probability <= 1:
            raise ValueError("swap_probability must be between 0 and 1")

    def __call__(
        self, a: Chromosome, b: Chromosome, rng: random.Random
    ) -> tuple[Chromosome, Chromosome]:
        _check_lengths(a, b)
        first, second = [], []
        for gene_a, gene_b in zip(a.routes, b.routes, strict=True):
            if rng.random() < self.swap_probability:
                gene_a, gene_b = gene_b, gene_a
            first.append(gene_a)
            second.append(gene_b)
        return Chromosome(tuple(first)), Chromosome(tuple(second))


@dataclass(frozen=True, slots=True)
class OnePointCrossover:
    """Cut both parents at the same aircraft index and swap the tails."""

    def __call__(
        self, a: Chromosome, b: Chromosome, rng: random.Random
    ) -> tuple[Chromosome, Chromosome]:
        _check_lengths(a, b)
        if len(a) < 2:
            return a, b
        cut = rng.randrange(1, len(a))
        return (
            Chromosome(a.routes[:cut] + b.routes[cut:]),
            Chromosome(b.routes[:cut] + a.routes[cut:]),
        )


Crossover = Callable[[Chromosome, Chromosome, random.Random], tuple[Chromosome, Chromosome]]


def _check_lengths(a: Chromosome, b: Chromosome) -> None:
    if len(a) != len(b):
        raise ValueError(f"parents have different lengths: {len(a)} and {len(b)}")


# --------------------------------------------------------------------------------------------
# Repair
# --------------------------------------------------------------------------------------------


def repair(route: Route, graph: SpaceTimeGraph, sampler: RouteSampler, rng: random.Random) -> Route:
    """Drop the legs that are not flown and fill the rest of the day with new legs.

    The result decodes to the same flights as ``route`` followed, if there is time left, by
    new legs drawn from ``sampler`` until the next take-off would fall after the last
    departure. Every leg of the result is expressed.
    """
    flown = route.expressed(graph)
    legs = [leg for leg, is_flown in zip(route.legs, flown, strict=True) if is_flown]
    here, ready = route.start, graph.config.first_departure
    slots = route.decode(graph)
    if slots:
        here = slots[-1].destination
        ready = slots[-1].arrival + graph.config.min_turnaround
    legs.extend(sampler.legs_from(here, ready, rng))
    return Route(route.start, tuple(legs))


# --------------------------------------------------------------------------------------------
# Mutation
# --------------------------------------------------------------------------------------------


def _position_before(route: Route, index: int) -> str:
    """Airport where the aircraft is before leg ``index`` (ignoring the time limit)."""
    here = route.start
    for leg in route.legs[:index]:
        here = leg.destination
    return here


def change_destination(
    route: Route, graph: SpaceTimeGraph, sampler: RouteSampler, rng: random.Random
) -> Route:
    """Send one leg to another airport: "fly to RJ" becomes "fly to BH"."""
    if not route.legs:
        return regrow_tail(route, graph, sampler, rng)
    index = rng.randrange(len(route.legs))
    here = _position_before(route, index)
    legs = list(route.legs)
    legs[index] = Leg(sampler.destination(here, rng), legs[index].wait)
    return Route(route.start, tuple(legs))


def shift_wait(
    route: Route, graph: SpaceTimeGraph, sampler: RouteSampler, rng: random.Random
) -> Route:
    """Wait one hour more or less before one leg, moving it (and the ones after) in time."""
    if not route.legs:
        return regrow_tail(route, graph, sampler, rng)
    index = rng.randrange(len(route.legs))
    legs = list(route.legs)
    leg = legs[index]
    wait = leg.wait + 1 if leg.wait == 0 or rng.random() < 0.5 else leg.wait - 1
    legs[index] = Leg(leg.destination, wait)
    return Route(route.start, tuple(legs))


def regrow_tail(
    route: Route, graph: SpaceTimeGraph, sampler: RouteSampler, rng: random.Random
) -> Route:
    """Keep the first legs of the day and replace the rest by new random legs."""
    cut = rng.randrange(len(route.legs) + 1)
    return Route(route.start, route.legs[:cut])  # repair() fills the day again


def change_start(
    route: Route, graph: SpaceTimeGraph, sampler: RouteSampler, rng: random.Random
) -> Route:
    """Start the day at another airport and draw a new route from there."""
    return Route(sampler.start(rng))  # repair() fills the day


RouteMutation = Callable[[Route, SpaceTimeGraph, RouteSampler, random.Random], Route]

DEFAULT_ROUTE_MUTATIONS: tuple[RouteMutation, ...] = (
    change_destination,
    shift_wait,
    regrow_tail,
    change_start,
)


@dataclass(slots=True)
class Mutation:
    """Mutate each gene (aircraft route) independently with probability ``rate``.

    A mutated gene gets one of ``operators``, chosen uniformly, and is then repaired. With the
    default ``rate=0.01`` a 400-aircraft chromosome has about four routes changed per child.

    Args:
        graph: The space-time graph.
        rate: Per-gene mutation probability (``pm``).
        guided: Draw new destinations and start airports in proportion to the demand.
        operators: Route mutations to choose from.
    """

    graph: SpaceTimeGraph
    rate: float = 0.01
    guided: bool = True
    operators: Sequence[RouteMutation] = DEFAULT_ROUTE_MUTATIONS
    _sampler: RouteSampler = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 <= self.rate <= 1:
            raise ValueError("mutation rate must be between 0 and 1")
        if not self.operators:
            raise ValueError("at least one route mutation is needed")
        self._sampler = RouteSampler(self.graph, guided=self.guided)

    def mutate_route(self, route: Route, rng: random.Random) -> Route:
        """Apply one random route mutation, then repair."""
        operator = rng.choice(self.operators)
        mutated = operator(route, self.graph, self._sampler, rng)
        return repair(mutated, self.graph, self._sampler, rng)

    def __call__(self, chromosome: Chromosome, rng: random.Random) -> Chromosome:
        routes = list(chromosome.routes)
        changed = False
        for index, route in enumerate(routes):
            if rng.random() < self.rate:
                routes[index] = self.mutate_route(route, rng)
                changed = True
        return Chromosome(tuple(routes)) if changed else chromosome


__all__ = [
    "Crossover",
    "Mutation",
    "OnePointCrossover",
    "RouteMutation",
    "UniformCrossover",
    "change_destination",
    "change_start",
    "regrow_tail",
    "repair",
    "shift_wait",
]
