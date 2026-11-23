"""The daily flight plan (TAB_PV) and its flight map (TAB_MV)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from flight_planning.config import ProblemConfig, format_time
from flight_planning.entities import Flight
from flight_planning.network import Network
from flight_planning.space_time import FlightSlot

FlightMapKey = tuple[str, str, int]
"""A cell of TAB_MV: ``(origin, destination, departure)``."""


@dataclass(frozen=True)
class DailyPlan:
    """All flights of one day (``PlanoDiarioXXX``).

    The assignment shows TAB_PV in two forms, and both are available here:
    :attr:`flights` (one list of flights) and :meth:`by_aircraft` (flights grouped per
    aircraft). :meth:`flight_map` gives TAB_MV.
    """

    flights: tuple[Flight, ...]

    def __post_init__(self) -> None:
        ids = [flight.id for flight in self.flights]
        if len(set(ids)) != len(ids):
            raise ValueError("flight ids must be unique")

    @classmethod
    def from_routes(cls, routes: Mapping[str, Sequence[FlightSlot]]) -> DailyPlan:
        """Build a plan from each aircraft's sequence of flight slots.

        Flights are numbered ``V0001``, ``V0002``, ... in order of departure (ties broken by
        aircraft id), so the numbering does not depend on the order of ``routes``.
        """
        legs = sorted(
            ((slot, aircraft_id) for aircraft_id, slots in routes.items() for slot in slots),
            key=lambda leg: (leg[0].departure, leg[1], leg[0]),
        )
        width = max(4, len(str(len(legs))))
        return cls(
            tuple(
                Flight(f"V{number:0{width}d}", aircraft_id, slot)
                for number, (slot, aircraft_id) in enumerate(legs, start=1)
            )
        )

    def __len__(self) -> int:
        return len(self.flights)

    def by_aircraft(self) -> dict[str, list[Flight]]:
        """TAB_PV per aircraft: each aircraft's flights, sorted by departure."""
        routes: dict[str, list[Flight]] = defaultdict(list)
        for flight in sorted(self.flights, key=lambda f: (f.departure, f.id)):
            routes[flight.aircraft_id].append(flight)
        return dict(sorted(routes.items()))

    def flight_map(self) -> dict[FlightMapKey, list[Flight]]:
        """TAB_MV: the flights operated in each (origin, destination, departure) cell.

        A cell can hold more than one flight when several aircraft fly the same route at the
        same time (useful on busy routes such as SP-RJ).
        """
        cells: dict[FlightMapKey, list[Flight]] = defaultdict(list)
        for flight in self.flights:
            cells[flight.origin, flight.destination, flight.departure].append(flight)
        return dict(cells)

    @property
    def aircraft_used(self) -> int:
        return len({flight.aircraft_id for flight in self.flights})

    @property
    def total_flight_time(self) -> int:
        """Sum of the flight times of all flights, in minutes."""
        return sum(flight.duration for flight in self.flights)

    def violations(self, network: Network, config: ProblemConfig | None = None) -> list[str]:
        """Consistency checks; returns a description of every problem found.

        Checks that each flight is a real slot of the space-time graph (known airports,
        correct flight time, on-the-hour departure inside the window), that the fleet size is
        respected, and that every aircraft's flights form a continuous route with at least
        ``min_turnaround`` minutes on the ground between them.
        """
        config = config or ProblemConfig()
        problems: list[str] = []
        allowed_departures = set(config.departure_times)

        for flight in self.flights:
            problems.extend(_flight_problems(flight, network, allowed_departures))

        routes = self.by_aircraft()
        if len(routes) > config.fleet_size:
            problems.append(f"{len(routes)} aircraft used, fleet has {config.fleet_size}")

        for aircraft_id, flights in routes.items():
            problems.extend(_route_problems(aircraft_id, flights, config.min_turnaround))
        return problems

    def is_valid(self, network: Network, config: ProblemConfig | None = None) -> bool:
        return not self.violations(network, config)


def _flight_problems(
    flight: Flight, network: Network, allowed_departures: Iterable[int]
) -> list[str]:
    codes = set(network.codes)
    if flight.origin not in codes or flight.destination not in codes:
        return [f"{flight.id}: unknown airport in {flight.origin}>>{flight.destination}"]
    if flight.origin == flight.destination:
        return [f"{flight.id}: origin and destination are both {flight.origin}"]
    problems = []
    if flight.departure not in allowed_departures:
        problems.append(f"{flight.id}: departure {format_time(flight.departure)} not allowed")
    expected = network.flight_time(flight.origin, flight.destination)
    if flight.duration != expected:
        problems.append(
            f"{flight.id}: lasts {flight.duration} min, "
            f"TAB_TV says {expected} min for {flight.origin}>>{flight.destination}"
        )
    return problems


def _route_problems(aircraft_id: str, flights: Sequence[Flight], min_turnaround: int) -> list[str]:
    problems = []
    for previous, following in pairwise(flights):
        if following.origin != previous.destination:
            problems.append(
                f"{aircraft_id}: lands at {previous.destination} ({previous.id}) "
                f"but next leaves {following.origin} ({following.id})"
            )
        elif following.departure - previous.arrival < min_turnaround:
            problems.append(
                f"{aircraft_id}: only {following.departure - previous.arrival} min on the ground "
                f"at {previous.destination} between {previous.id} and {following.id}"
            )
    return problems
