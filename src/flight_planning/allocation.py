"""Passenger allocation: route the daily demand (TAB_OD) onto a given flight plan.

Given a :class:`~flight_planning.plan.DailyPlan` - which flights exist and when - this module
decides which flights every passenger takes. The result fills the ``#passag`` column of
TAB_AV and the itinerary list of TAB_AP.

The genetic algorithm will call this once per individual and generation, so it has to be
fast and deterministic. It is a **greedy heuristic** in three rounds, following the priority
set by the assignment ("prioritise direct flights or the fewest connections"):

1. **Direct** - every origin-destination (OD) pair first fills the direct flights on its
   route. All direct flights of a route take the same time, so the order does not matter.
2. **One connection** - the remaining passengers look for two-flight itineraries
   ``origin -> hub -> destination``.
3. **Two connections** - whoever is still waiting looks for three-flight itineraries
   ``origin -> hub1 -> hub2 -> destination``.

Inside rounds 2 and 3 the itineraries are taken **shortest travel time first**, across all OD
pairs at once, until either the demand or the seats run out. Listing every possible itinerary
up front would be too slow (there can be millions of three-flight combinations), so each round
keeps one *candidate* per anchor flight - the first flight for round 2, the middle flight for
round 3 - and completes it with the best feasible legs:

* the leg *after* the anchor is the **earliest** flight on that route with free seats that
  leaves at least ``min_connection`` minutes after the anchor lands;
* the leg *before* the anchor (round 3) is the **latest** flight on that route with free seats
  that lands at least ``min_connection`` minutes before the anchor leaves.

Every flight on a route has the same duration, so "earliest departure" is also "earliest
arrival", and this choice gives the shortest trip through that anchor. Candidates sit in a
priority queue keyed by travel time. Seats only ever get taken, so a candidate can only get
worse; when one is popped it is re-evaluated, and pushed back if its travel time grew
(*lazy evaluation*). This keeps the "shortest first" order exact without rescanning the
queue.

Passengers are handled in blocks (:class:`PassengerGroup`) instead of one by one: all
passengers of one OD pair on the same itinerary are a single group. Individual boarding
passes (TAB_AP) are only produced on demand by :meth:`PassengerAllocation.passenger_table`.
"""

from __future__ import annotations

import heapq
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from flight_planning.config import ProblemConfig
from flight_planning.entities import Flight, Itinerary, Passenger, iter_passengers
from flight_planning.network import Network
from flight_planning.plan import DailyPlan

Pair = tuple[str, str]
"""An origin-destination pair ``(origin_code, destination_code)``."""


@dataclass(frozen=True, slots=True)
class PassengerGroup:
    """Passengers of one origin-destination pair who all fly the same itinerary."""

    itinerary: Itinerary
    size: int

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("a passenger group needs at least one passenger")

    @property
    def pair(self) -> Pair:
        return self.itinerary.origin, self.itinerary.destination

    @property
    def total_travel_time(self) -> int:
        """Sum of the travel times of all passengers in the group, in minutes."""
        return self.size * self.itinerary.travel_time

    def __str__(self) -> str:
        legs = " | ".join(flight.id for flight in self.itinerary.flights)
        origin, destination = self.pair
        return f"{self.size:>4} x {origin}>>{destination} [{legs}]"


@dataclass(frozen=True)
class PassengerAllocation:
    """Where every passenger of the day flies - the outcome of :func:`allocate_passengers`.

    Attributes:
        groups: Served passengers, grouped by itinerary.
        unserved: Passengers left without a trip, per OD pair (only pairs with a shortfall).
        loads: Passengers on board of every flight of the plan, by flight id (TAB_AV
            ``#passag``). Flights nobody takes are listed with 0.
        capacity: Seats per flight used for the allocation.
    """

    groups: tuple[PassengerGroup, ...]
    unserved: Mapping[Pair, int]
    loads: Mapping[str, int]
    capacity: int

    @property
    def served(self) -> int:
        """Passengers who get a trip."""
        return sum(group.size for group in self.groups)

    @property
    def total_unserved(self) -> int:
        return sum(self.unserved.values())

    @property
    def total_travel_time(self) -> int:
        """Sum over served passengers of first take-off to last landing, in minutes."""
        return sum(group.total_travel_time for group in self.groups)

    @property
    def mean_travel_time(self) -> float:
        """Average travel time of a served passenger, in minutes (0 if nobody flies)."""
        served = self.served
        return self.total_travel_time / served if served else 0.0

    def passengers_by_connections(self) -> dict[int, int]:
        """How many served passengers fly direct (0), with 1 connection, with 2, ..."""
        counts: Counter[int] = Counter()
        for group in self.groups:
            counts[group.itinerary.connections] += group.size
        return dict(sorted(counts.items()))

    @property
    def seat_occupancy(self) -> float:
        """Fraction of the seats offered by the plan that are taken (0 for an empty plan)."""
        seats = len(self.loads) * self.capacity
        return sum(self.loads.values()) / seats if seats else 0.0

    def passenger_table(self, network: Network) -> Iterator[tuple[Passenger, Itinerary | None]]:
        """TAB_AP: every passenger of TAB_OD with their itinerary (``None`` if unserved).

        Passengers are numbered exactly as :func:`~flight_planning.entities.iter_passengers`
        does. Inside an OD pair, the first ones get the groups in order (direct flights
        first, then by departure) and the last ``unserved[pair]`` are left without a trip.
        """
        by_pair: dict[Pair, list[PassengerGroup]] = defaultdict(list)
        for group in self.groups:
            by_pair[group.pair].append(group)

        current: Pair | None = None
        seats: Iterator[Itinerary] = iter(())
        for passenger in iter_passengers(network):
            pair = (passenger.origin, passenger.destination)
            if pair != current:
                current = pair
                seats = _expand(by_pair.get(pair, []))
            yield passenger, next(seats, None)

    def violations(self, network: Network, config: ProblemConfig | None = None) -> list[str]:
        """Consistency checks; returns a description of every problem found.

        Checks that every itinerary can be flown (connections, minimum connection time,
        maximum number of connections), that no flight carries more than ``capacity``
        passengers and that ``loads`` match the groups, and that served plus unserved
        passengers equal the demand of every OD pair - nobody is invented or lost.
        """
        config = config or ProblemConfig()
        problems: list[str] = []
        boarded: Counter[str] = Counter()
        served: Counter[Pair] = Counter()

        for group in self.groups:
            trip = group.itinerary
            problems.extend(f"{group}: {issue}" for issue in trip.violations(config.min_connection))
            if trip.connections > config.max_connections:
                problems.append(f"{group}: {trip.connections} connections")
            for flight in trip.flights:
                boarded[flight.id] += group.size
            served[group.pair] += group.size

        for flight_id in boarded.keys() - self.loads.keys():
            problems.append(f"{flight_id} carries passengers but is not in the plan")
        for flight_id, load in self.loads.items():
            if load != boarded[flight_id]:
                problems.append(f"{flight_id}: load {load} but {boarded[flight_id]} boarded")
            if load > self.capacity:
                problems.append(f"{flight_id}: {load} passengers, capacity is {self.capacity}")

        for pair in {*network.demands, *served, *self.unserved}:
            demand = network.demand(*pair)
            accounted = served[pair] + self.unserved.get(pair, 0)
            if accounted != demand:
                origin, destination = pair
                problems.append(
                    f"{origin}>>{destination}: {served[pair]} served + "
                    f"{self.unserved.get(pair, 0)} unserved != demand {demand}"
                )
        return problems

    def is_valid(self, network: Network, config: ProblemConfig | None = None) -> bool:
        return not self.violations(network, config)


def _expand(groups: Sequence[PassengerGroup]) -> Iterator[Itinerary]:
    for group in groups:
        for _ in range(group.size):
            yield group.itinerary


def allocate_passengers(
    plan: DailyPlan, network: Network, config: ProblemConfig | None = None
) -> PassengerAllocation:
    """Assign the demand of ``network`` to the flights of ``plan`` (see the module docstring).

    The plan is assumed to be valid (see :meth:`DailyPlan.violations`); this function does
    not check aircraft routes. Every flight offers ``config.aircraft_capacity`` seats, and
    itineraries have at most ``config.max_connections`` connections of at least
    ``config.min_connection`` minutes. The result is deterministic.
    """
    return _Allocator(plan, network, config or ProblemConfig()).run()


Legs = tuple[int, ...]
"""An itinerary as indices into ``_Allocator.flights``."""

Completion = Callable[[Pair, int], Legs | None]
"""Builds the best itinerary for an OD pair through a given anchor flight, or ``None``."""


class _Allocator:
    """Mutable state of one allocation run. Flights are referred to by integer index."""

    def __init__(self, plan: DailyPlan, network: Network, config: ProblemConfig) -> None:
        self.network = network
        self.config = config
        self.flights: tuple[Flight, ...] = tuple(
            sorted(plan.flights, key=lambda f: (f.departure, f.id))
        )
        self.seats = [config.aircraft_capacity] * len(self.flights)
        self.remaining = {pair: network.demand(*pair) for pair in network.pairs()}
        self.booked: Counter[Legs] = Counter()

        # Flights of each route, sorted by departure (hence also by arrival).
        by_route: dict[Pair, list[int]] = defaultdict(list)
        for index, flight in enumerate(self.flights):
            by_route[flight.origin, flight.destination].append(index)
        self.by_route = dict(by_route)
        self.departures = {
            route: [self.flights[i].departure for i in items] for route, items in by_route.items()
        }
        self.arrivals = {
            route: [self.flights[i].arrival for i in items] for route, items in by_route.items()
        }

    # -- the three rounds -------------------------------------------------------------------

    def run(self) -> PassengerAllocation:
        self._direct()
        if self.config.max_connections >= 1:
            self._shortest_first(self._one_connection_anchors(), self._complete_one_connection)
        if self.config.max_connections >= 2:
            self._shortest_first(self._two_connection_anchors(), self._complete_two_connections)
        return self._result()

    def _direct(self) -> None:
        for pair, flights in self.by_route.items():
            for index in flights:
                if not self.remaining[pair]:
                    break
                self._book((index,), pair)

    def _one_connection_anchors(self) -> Iterator[tuple[Pair, int]]:
        """Anchor = first leg: any flight leaving the origin towards a hub."""
        for pair in self._waiting_pairs():
            origin, destination = pair
            for (start, hub), flights in self.by_route.items():
                if start == origin and hub != destination:
                    for index in flights:
                        yield pair, index

    def _two_connection_anchors(self) -> Iterator[tuple[Pair, int]]:
        """Anchor = middle leg: any flight between two airports other than origin and dest."""
        for pair in self._waiting_pairs():
            for (hub1, hub2), flights in self.by_route.items():
                if hub1 not in pair and hub2 not in pair:
                    for index in flights:
                        yield pair, index

    def _complete_one_connection(self, pair: Pair, first: int) -> Legs | None:
        if not self.seats[first]:
            return None
        flight = self.flights[first]
        second = self._earliest((flight.destination, pair[1]), flight.arrival)
        return None if second is None else (first, second)

    def _complete_two_connections(self, pair: Pair, middle: int) -> Legs | None:
        if not self.seats[middle]:
            return None
        flight = self.flights[middle]
        first = self._latest((pair[0], flight.origin), flight.departure)
        if first is None:
            return None
        last = self._earliest((flight.destination, pair[1]), flight.arrival)
        return None if last is None else (first, middle, last)

    def _shortest_first(self, anchors: Iterator[tuple[Pair, int]], complete: Completion) -> None:
        """Book itineraries in order of travel time, using a lazily updated priority queue."""
        rank = {pair: number for number, pair in enumerate(self.remaining)}
        pairs = list(self.remaining)
        queue: list[tuple[int, int, int]] = []  # (travel time, pair rank, anchor flight)
        for pair, anchor in anchors:
            legs = complete(pair, anchor)
            if legs is not None:
                queue.append((self._travel_time(legs), rank[pair], anchor))
        heapq.heapify(queue)

        while queue:
            travel_time, pair_rank, anchor = heapq.heappop(queue)
            pair = pairs[pair_rank]
            if not self.remaining[pair]:
                continue
            legs = complete(pair, anchor)
            if legs is None:
                continue  # this anchor can no longer reach the destination
            current = self._travel_time(legs)
            if current > travel_time:  # got worse since it was queued: wait for its turn
                heapq.heappush(queue, (current, pair_rank, anchor))
                continue
            self._book(legs, pair)
            if self.remaining[pair]:  # seats may be left through the same anchor
                heapq.heappush(queue, (current, pair_rank, anchor))

    # -- helpers ----------------------------------------------------------------------------

    def _waiting_pairs(self) -> list[Pair]:
        return [pair for pair, waiting in self.remaining.items() if waiting]

    def _earliest(self, route: Pair, landed: int) -> int | None:
        """First flight on ``route`` with a free seat that a passenger landed at ``landed``
        can still catch."""
        flights = self.by_route.get(route)
        if flights is None:
            return None
        start = bisect_left(self.departures[route], landed + self.config.min_connection)
        for index in flights[start:]:
            if self.seats[index]:
                return index
        return None

    def _latest(self, route: Pair, leaving: int) -> int | None:
        """Last flight on ``route`` with a free seat that lands in time to catch a flight
        leaving at ``leaving``."""
        flights = self.by_route.get(route)
        if flights is None:
            return None
        stop = bisect_right(self.arrivals[route], leaving - self.config.min_connection)
        for index in reversed(flights[:stop]):
            if self.seats[index]:
                return index
        return None

    def _travel_time(self, legs: Legs) -> int:
        return self.flights[legs[-1]].arrival - self.flights[legs[0]].departure

    def _book(self, legs: Legs, pair: Pair) -> None:
        count = min(self.remaining[pair], *(self.seats[index] for index in legs))
        for index in legs:
            self.seats[index] -= count
        self.remaining[pair] -= count
        self.booked[legs] += count

    def _result(self) -> PassengerAllocation:
        rank = {pair: number for number, pair in enumerate(self.remaining)}
        groups = sorted(
            (
                PassengerGroup(Itinerary(tuple(self.flights[i] for i in legs)), size)
                for legs, size in self.booked.items()
            ),
            key=lambda g: (
                rank[g.pair],
                g.itinerary.connections,
                g.itinerary.departure,
                [f.id for f in g.itinerary.flights],
            ),
        )
        capacity = self.config.aircraft_capacity
        loads = {
            flight.id: capacity - seats
            for flight, seats in zip(self.flights, self.seats, strict=True)
        }
        unserved = {pair: waiting for pair, waiting in self.remaining.items() if waiting}
        return PassengerAllocation(
            groups=tuple(groups),
            unserved=MappingProxyType(unserved),
            loads=MappingProxyType(loads),
            capacity=capacity,
        )
