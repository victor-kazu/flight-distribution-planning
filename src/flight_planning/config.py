"""Problem parameters taken from the assignment statement.

All times in the package are integer **minutes since 00:00** of the planned day. Every flight
in the problem departs and arrives on the hour, so these values are always multiples of 60.
"""

from __future__ import annotations

from dataclasses import dataclass

MINUTES_PER_HOUR = 60
MAX_SUPPORTED_CONNECTIONS = 2
"""Passenger allocation searches itineraries of up to three flights."""


@dataclass(frozen=True, slots=True)
class ProblemConfig:
    """Fixed parameters of one planning scenario.

    The defaults reproduce the scenario in the assignment. Keeping them in one object (instead
    of module-level constants) lets experiments try smaller fleets or other time windows.

    Attributes:
        fleet_size: Maximum number of aircraft available for the day.
        aircraft_capacity: Seats per aircraft (all aircraft are identical).
        first_departure: Earliest take-off time, in minutes (06:00).
        last_departure: Latest take-off time, in minutes (21:00).
        min_connection: Minimum time a passenger needs between two flights at a connecting
            airport, in minutes.
        min_turnaround: Minimum time an aircraft stays on the ground between landing and its
            next take-off, in minutes. The statement only fixes the passenger connection time;
            using the same 60 min for aircraft is a modelling choice of this project.
        max_connections: Most aircraft changes a passenger may make on one trip (2 means up to
            three flights). Passenger allocation supports 0, 1 or 2.
    """

    fleet_size: int = 400
    aircraft_capacity: int = 200
    first_departure: int = 6 * MINUTES_PER_HOUR
    last_departure: int = 21 * MINUTES_PER_HOUR
    min_connection: int = 60
    min_turnaround: int = 60
    max_connections: int = 2

    def __post_init__(self) -> None:
        if self.fleet_size <= 0 or self.aircraft_capacity <= 0:
            raise ValueError("fleet_size and aircraft_capacity must be positive")
        if not 0 <= self.first_departure <= self.last_departure:
            raise ValueError("departure window must satisfy 0 <= first <= last")
        for name in ("first_departure", "last_departure", "min_connection", "min_turnaround"):
            if getattr(self, name) % MINUTES_PER_HOUR:
                raise ValueError(f"{name} must be a whole number of hours")
        if self.min_connection < 0 or self.min_turnaround < 0:
            raise ValueError("min_connection and min_turnaround must be non-negative")
        if not 0 <= self.max_connections <= MAX_SUPPORTED_CONNECTIONS:
            raise ValueError(f"max_connections must be between 0 and {MAX_SUPPORTED_CONNECTIONS}")

    @property
    def departure_times(self) -> range:
        """Every allowed take-off time: 06:00, 07:00, ..., 21:00 (16 slots by default)."""
        return range(self.first_departure, self.last_departure + 1, MINUTES_PER_HOUR)


def format_time(minutes: int) -> str:
    """Format minutes since midnight as ``HH:MM``, adding ``+1`` after midnight.

    >>> format_time(6 * 60)
    '06:00'
    >>> format_time(27 * 60)
    '03:00+1'
    """
    days, minute_of_day = divmod(minutes, 24 * MINUTES_PER_HOUR)
    hours, mins = divmod(minute_of_day, MINUTES_PER_HOUR)
    suffix = f"+{days}" if days else ""
    return f"{hours:02d}:{mins:02d}{suffix}"
