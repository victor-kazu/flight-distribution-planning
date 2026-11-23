"""Domain objects: aircraft, flights (TAB_AV), passengers and itineraries (TAB_AP)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

from flight_planning.config import ProblemConfig, format_time
from flight_planning.network import Network
from flight_planning.space_time import FlightSlot


@dataclass(frozen=True, slots=True)
class Aircraft:
    """One aircraft of the fleet, identified by its registration (``aeronaveAAA``)."""

    id: str
    capacity: int = 200


def make_fleet(config: ProblemConfig | None = None) -> tuple[Aircraft, ...]:
    """Create the fleet: ``A001`` ... ``A400`` with the configured capacity."""
    config = config or ProblemConfig()
    width = max(3, len(str(config.fleet_size)))
    return tuple(
        Aircraft(f"A{number:0{width}d}", config.aircraft_capacity)
        for number in range(1, config.fleet_size + 1)
    )


@dataclass(frozen=True, slots=True)
class Flight:
    """A flight slot operated by a specific aircraft - one row of TAB_AV (``vooVVVV``).

    The number of passengers on board is not stored here: it is the result of passenger
    allocation (stage 2), not part of the schedule.
    """

    id: str
    aircraft_id: str
    slot: FlightSlot

    @property
    def origin(self) -> str:
        return self.slot.origin

    @property
    def destination(self) -> str:
        return self.slot.destination

    @property
    def departure(self) -> int:
        return self.slot.departure

    @property
    def arrival(self) -> int:
        return self.slot.arrival

    @property
    def duration(self) -> int:
        return self.slot.duration

    def __str__(self) -> str:
        return f"{self.id} [{self.aircraft_id}] {self.slot}"


@dataclass(frozen=True, slots=True)
class Passenger:
    """One passenger (``passageiroPPPPP``) and the trip they need to make."""

    id: str
    origin: str
    destination: str


def iter_passengers(network: Network) -> Iterator[Passenger]:
    """Issue one boarding pass per passenger in TAB_OD (``P000001``, ``P000002``, ...).

    Passengers are generated lazily, grouped by origin-destination pair in table order.
    """
    width = max(6, len(str(network.total_demand)))
    number = 0
    for origin, destination in network.pairs():
        for _ in range(network.demand(origin, destination)):
            number += 1
            yield Passenger(f"P{number:0{width}d}", origin, destination)


@dataclass(frozen=True, slots=True)
class Itinerary:
    """The sequence of flights a passenger takes - the flight list of one TAB_AP row."""

    flights: tuple[Flight, ...]

    def __post_init__(self) -> None:
        if not self.flights:
            raise ValueError("an itinerary needs at least one flight")

    @property
    def origin(self) -> str:
        return self.flights[0].origin

    @property
    def destination(self) -> str:
        return self.flights[-1].destination

    @property
    def departure(self) -> int:
        return self.flights[0].departure

    @property
    def arrival(self) -> int:
        return self.flights[-1].arrival

    @property
    def travel_time(self) -> int:
        """Minutes from the first take-off to the last landing, including connections."""
        return self.arrival - self.departure

    @property
    def connections(self) -> int:
        """Number of aircraft changes (0 for a direct flight)."""
        return len(self.flights) - 1

    def violations(self, min_connection: int) -> list[str]:
        """Reasons why this itinerary cannot be flown; empty if it is valid.

        Each next flight must leave from the airport where the previous one landed, at least
        ``min_connection`` minutes after landing.
        """
        problems = []
        for previous, following in pairwise(self.flights):
            if following.origin != previous.destination:
                problems.append(
                    f"{following.id} leaves {following.origin} but {previous.id} "
                    f"lands at {previous.destination}"
                )
            elif following.departure - previous.arrival < min_connection:
                problems.append(
                    f"connection {previous.id}->{following.id} at {previous.destination} "
                    f"is shorter than {min_connection} min "
                    f"({format_time(previous.arrival)} -> {format_time(following.departure)})"
                )
        return problems
