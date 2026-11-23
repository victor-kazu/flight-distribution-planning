"""The static data of the problem: airports, flight times (TAB_TV) and demand (TAB_OD)."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import MappingProxyType

from flight_planning.config import MINUTES_PER_HOUR


@dataclass(frozen=True, slots=True)
class Airport:
    """An airport, identified by the two-letter code used in the assignment (e.g. ``SP``)."""

    code: str
    name: str

    def __str__(self) -> str:
        return self.code


Matrix = Mapping[tuple[str, str], int]
"""An origin-destination matrix indexed by ``(origin_code, destination_code)``."""


class Network:
    """Airports plus the two input tables of the assignment.

    Args:
        airports: The airports, in the order used to print tables.
        flight_times: ``TAB_TV`` - flight time in minutes for every ordered pair of distinct
            airports. Must be a positive multiple of 60.
        demand: ``TAB_OD`` - passengers per day wanting to fly from origin to destination.
            Pairs that are missing are treated as zero demand.

    Raises:
        ValueError: If a table refers to an unknown airport, a flight time is missing or not
            a positive whole number of hours, or a demand value is negative.
    """

    def __init__(
        self,
        airports: Sequence[Airport],
        flight_times: Matrix,
        demand: Matrix,
    ) -> None:
        self._airports = tuple(airports)
        self._by_code = {airport.code: airport for airport in self._airports}
        if len(self._by_code) != len(self._airports):
            raise ValueError("airport codes must be unique")

        for origin, destination in (*flight_times, *demand):
            for code in (origin, destination):
                if code not in self._by_code:
                    raise ValueError(f"unknown airport code {code!r}")

        for origin, destination in self.pairs():
            minutes = flight_times.get((origin, destination))
            if minutes is None:
                raise ValueError(f"missing flight time {origin}->{destination}")
            if minutes <= 0 or minutes % MINUTES_PER_HOUR:
                raise ValueError(
                    f"flight time {origin}->{destination} must be a positive multiple "
                    f"of {MINUTES_PER_HOUR} min, got {minutes}"
                )
        if any(value < 0 for value in demand.values()):
            raise ValueError("demand values must be non-negative")

        self._flight_times = MappingProxyType({pair: flight_times[pair] for pair in self.pairs()})
        self._demand = MappingProxyType(
            {pair: count for pair, count in demand.items() if count > 0}
        )

    @classmethod
    def from_csv(cls, airports: Path, flight_times: Path, demand: Path) -> Network:
        """Load a network from three CSV files (see ``src/flight_planning/data``)."""
        airport_list = _read_airports(airports)
        return cls(airport_list, _read_matrix(flight_times), _read_matrix(demand))

    @classmethod
    def default(cls) -> Network:
        """The 14-airport network given in the assignment."""
        root = resources.files("flight_planning") / "data"
        with (
            resources.as_file(root / "airports.csv") as airports,
            resources.as_file(root / "flight_times.csv") as flight_times,
            resources.as_file(root / "demand.csv") as demand,
        ):
            return cls.from_csv(airports, flight_times, demand)

    @property
    def airports(self) -> tuple[Airport, ...]:
        return self._airports

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(airport.code for airport in self._airports)

    def airport(self, code: str) -> Airport:
        """Look up an airport by code."""
        try:
            return self._by_code[code]
        except KeyError:
            raise KeyError(f"unknown airport code {code!r}") from None

    def pairs(self) -> Iterator[tuple[str, str]]:
        """Every ordered pair of distinct airports (14 x 13 = 182 by default)."""
        for origin in self.codes:
            for destination in self.codes:
                if origin != destination:
                    yield origin, destination

    def flight_time(self, origin: str, destination: str) -> int:
        """Flight time in minutes from ``origin`` to ``destination`` (TAB_TV)."""
        try:
            return self._flight_times[origin, destination]
        except KeyError:
            raise KeyError(f"no route {origin}->{destination}") from None

    def demand(self, origin: str, destination: str) -> int:
        """Passengers per day wanting to fly from ``origin`` to ``destination`` (TAB_OD)."""
        return self._demand.get((origin, destination), 0)

    @property
    def flight_times(self) -> Matrix:
        """Read-only view of TAB_TV."""
        return self._flight_times

    @property
    def demands(self) -> Matrix:
        """Read-only view of TAB_OD (only pairs with positive demand)."""
        return self._demand

    @property
    def total_demand(self) -> int:
        """Passengers per day over all origin-destination pairs (242,000 by default)."""
        return sum(self._demand.values())

    def __repr__(self) -> str:
        return f"Network(airports={len(self._airports)}, total_demand={self.total_demand})"


def _read_airports(path: Path) -> list[Airport]:
    with path.open(newline="", encoding="utf-8") as file:
        return [Airport(row["code"], row["name"]) for row in csv.DictReader(file)]


def _read_matrix(path: Path) -> dict[tuple[str, str], int]:
    """Read a square CSV matrix: header row = destinations, first column = origins.

    The diagonal (origin == destination) is ignored.
    """
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        destinations = next(reader)[1:]
        matrix: dict[tuple[str, str], int] = {}
        for origin, *values in reader:
            if len(values) != len(destinations):
                raise ValueError(f"{path.name}: row {origin!r} has {len(values)} values")
            for destination, value in zip(destinations, values, strict=True):
                if origin != destination:
                    matrix[origin, destination] = int(value)
    return matrix
