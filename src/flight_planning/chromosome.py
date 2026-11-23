"""Chromosome encoding: how one candidate daily plan is written down for the genetic algorithm.

A **chromosome** has one **gene per aircraft**: the aircraft's :class:`Route` for the day. A
route does not store flights with fixed times. It stores *instructions*:

* ``start`` - the airport where the aircraft spends the night before the planned day;
* ``legs`` - a list of :class:`Leg` ``(destination, wait)``: "fly to ``destination``, after
  waiting ``wait`` extra hours on the ground".

The **decoder** (:meth:`Route.decode`) turns these instructions into flight slots by walking
through the space-time graph:

1. the aircraft is at ``start`` and ready at ``first_departure`` (06:00);
2. for each leg it takes off at ``ready + wait`` hours and lands after the TAB_TV flight time;
3. it is ready again ``min_turnaround`` minutes after landing, at the new airport.

Because times are *derived* instead of stored, every chromosome decodes to a valid
:class:`~flight_planning.plan.DailyPlan`: routes are continuous and respect the turnaround by
construction. Two kinds of legs are simply not expressed (biologists call such silent genes
*introns*):

* a leg whose take-off would fall after ``last_departure`` (21:00) - it and every leg after it
  are dropped;
* a leg to the airport the aircraft is already at - it is skipped.

This matters for the genetic operators (stage 5): crossover and mutation can cut, swap and
change legs freely and the child is still a feasible plan, so no repair step or penalty for
infeasible plans is needed. Introns also give mutation room to work: a dropped leg can come
back to life when an earlier leg is shortened.

The encoding is close to how the assignment writes TAB_PV per aircraft
(``aeronave01{voo011, ... voo01V}``): gene ``i`` is the day of aircraft ``i`` of the fleet.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from flight_planning.config import MINUTES_PER_HOUR, format_time
from flight_planning.entities import make_fleet
from flight_planning.plan import DailyPlan
from flight_planning.space_time import FlightSlot, SpaceTimeGraph


@dataclass(frozen=True, slots=True)
class Leg:
    """One instruction of a route: fly to ``destination`` after ``wait`` extra hours.

    ``wait`` counts whole hours on top of the earliest possible take-off: 06:00 for the first
    leg of the day, landing + ``min_turnaround`` for the others.
    """

    destination: str
    wait: int = 0

    def __post_init__(self) -> None:
        if self.wait < 0:
            raise ValueError(f"wait must be non-negative, got {self.wait}")

    def __str__(self) -> str:
        return f"{self.destination}+{self.wait}h" if self.wait else self.destination


@dataclass(frozen=True, slots=True)
class Route:
    """The gene of one aircraft: where it starts and the legs it tries to fly."""

    start: str
    legs: tuple[Leg, ...] = ()

    def decode(self, graph: SpaceTimeGraph) -> list[FlightSlot]:
        """The flight slots this route expresses, in order. Never produces an invalid route."""
        return [slot for slot, _ in self._walk(graph)]

    def expressed(self, graph: SpaceTimeGraph) -> list[bool]:
        """For each leg, whether it becomes a flight (``False`` marks an intron)."""
        flown = {index for _, index in self._walk(graph)}
        return [index in flown for index in range(len(self.legs))]

    def _walk(self, graph: SpaceTimeGraph) -> Iterator[tuple[FlightSlot, int]]:
        """Yield each flown slot with the index of the leg that produced it."""
        config = graph.config
        here, ready = self.start, config.first_departure
        for index, leg in enumerate(self.legs):
            if leg.destination == here:
                continue
            departure = ready + leg.wait * MINUTES_PER_HOUR
            if departure > config.last_departure:
                return
            slot = graph.slot(here, leg.destination, departure)
            yield slot, index
            here, ready = slot.destination, slot.arrival + config.min_turnaround

    def __str__(self) -> str:
        return " > ".join([self.start, *map(str, self.legs)])


@dataclass(frozen=True, slots=True)
class Chromosome:
    """A candidate solution: one :class:`Route` per aircraft of the fleet.

    ``routes[i]`` is flown by the ``i``-th aircraft of :func:`~flight_planning.entities.make_fleet`
    (``A001``, ``A002``, ...). An aircraft whose route has no expressed leg stays on the
    ground, so a chromosome may use fewer aircraft than it has genes.
    """

    routes: tuple[Route, ...]

    def __len__(self) -> int:
        return len(self.routes)

    def decode(self, graph: SpaceTimeGraph) -> DailyPlan:
        """Build the daily plan (TAB_PV) that this chromosome describes.

        Raises:
            ValueError: If there are more routes than aircraft in the fleet.
        """
        fleet = make_fleet(graph.config)
        if len(self.routes) > len(fleet):
            raise ValueError(f"{len(self.routes)} routes but the fleet has {len(fleet)} aircraft")
        return DailyPlan.from_routes(
            {
                aircraft.id: route.decode(graph)
                for aircraft, route in zip(fleet, self.routes, strict=False)
            }
        )

    def intron_count(self, graph: SpaceTimeGraph) -> int:
        """Total number of legs that are not expressed as flights."""
        return sum(route.expressed(graph).count(False) for route in self.routes)

    def describe(self, graph: SpaceTimeGraph, aircraft: Sequence[int] = range(3)) -> str:
        """Human-readable genotype and phenotype of a few genes, for notebooks and logs."""
        fleet = make_fleet(graph.config)
        lines = []
        for index in aircraft:
            route = self.routes[index]
            flights = ", ".join(
                f"{s.origin}>>{s.destination} {format_time(s.departure)}"
                for s in route.decode(graph)
            )
            lines.append(f"{fleet[index].id}: {route}\n      -> {flights or 'stays on the ground'}")
        return "\n".join(lines)
