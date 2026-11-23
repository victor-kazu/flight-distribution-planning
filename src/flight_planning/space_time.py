"""The space-time graph: every flight that *could* be operated during the day.

A node of the graph is a pair ``(airport, time)``. There are two kinds of arcs:

* **flight arcs** ``(origin, t) -> (destination, t + flight_time)``, one for every ordered pair
  of airports and every allowed departure time. We call each one a :class:`FlightSlot`;
* **ground arcs** ``(airport, t) -> (airport, t + 60)``, which mean "stay on the ground".

An aircraft's day is then a path through this graph (fly, wait, fly, ...), and so is a
passenger's trip. The graph is fixed by the input data; the genetic algorithm chooses *which*
flight arcs are actually flown and by which aircraft.

With 14 airports and 16 departure times there are 14 x 13 x 16 = 2912 flight slots, matching
the count given in the assignment for the flight map ``TAB_MV``.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from flight_planning.config import ProblemConfig, format_time
from flight_planning.network import Network


@dataclass(frozen=True, slots=True, order=True)
class FlightSlot:
    """One possible flight: a route at a given departure time, independent of the aircraft.

    Ordering is by departure time first, which is the natural order to schedule flights in.
    """

    departure: int
    origin: str
    destination: str
    arrival: int

    @property
    def duration(self) -> int:
        """Flight time in minutes."""
        return self.arrival - self.departure

    def __str__(self) -> str:
        return (
            f"{self.origin}>>{self.destination} "
            f"{format_time(self.departure)}-{format_time(self.arrival)}"
        )


class SpaceTimeGraph:
    """All flight slots of one day, indexed for the lookups the algorithm needs.

    Args:
        network: Airports and flight times.
        config: Departure window (06:00-21:00 by default).
    """

    def __init__(self, network: Network, config: ProblemConfig | None = None) -> None:
        self.network = network
        self.config = config or ProblemConfig()

        slots = sorted(
            FlightSlot(
                departure, origin, destination, departure + network.flight_time(origin, destination)
            )
            for origin, destination in network.pairs()
            for departure in self.config.departure_times
        )
        self._slots = tuple(slots)
        self._by_key = {(s.origin, s.destination, s.departure): s for s in slots}
        by_origin: dict[str, list[FlightSlot]] = {code: [] for code in network.codes}
        for slot in slots:  # already sorted by departure
            by_origin[slot.origin].append(slot)
        self._by_origin: Mapping[str, Sequence[FlightSlot]] = {
            code: tuple(items) for code, items in by_origin.items()
        }
        self._departure_times = {
            code: [s.departure for s in items] for code, items in self._by_origin.items()
        }

    @property
    def slots(self) -> tuple[FlightSlot, ...]:
        """Every flight slot, sorted by departure time."""
        return self._slots

    def __len__(self) -> int:
        return len(self._slots)

    def slot(self, origin: str, destination: str, departure: int) -> FlightSlot:
        """The slot flying ``origin -> destination`` departing at ``departure`` minutes."""
        try:
            return self._by_key[origin, destination, departure]
        except KeyError:
            raise KeyError(
                f"no flight slot {origin}>>{destination} at {format_time(departure)}"
            ) from None

    def departures(self, airport: str, not_before: int = 0) -> Sequence[FlightSlot]:
        """Slots leaving ``airport`` at or after ``not_before``, sorted by departure.

        This is the core query for following a path through the graph: an aircraft (or a
        passenger) that is at ``airport`` and ready at time ``t`` can take any of
        ``departures(airport, t)``.
        """
        start = bisect_left(self._departure_times[airport], not_before)
        return self._by_origin[airport][start:]

    def nodes(self) -> list[tuple[str, int]]:
        """Every ``(airport, time)`` node touched by a flight arc, sorted by time."""
        found = {(s.origin, s.departure) for s in self._slots}
        found |= {(s.destination, s.arrival) for s in self._slots}
        return sorted(found, key=lambda node: (node[1], self.network.codes.index(node[0])))
