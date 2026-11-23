# Flight Distribution Planning

[![CI](https://github.com/victor-kazu/flight-distribution-planning/actions/workflows/ci.yml/badge.svg)](https://github.com/victor-kazu/flight-distribution-planning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A genetic algorithm that builds a daily plan of Brazilian domestic flights and allocates
passengers to them, using connections where needed.

> 🇧🇷 **Resumo em português:** este repositório resolve o projeto final de *PSI3472 – Sistemas
> Eletrônicos Inteligentes II* (Escola Politécnica da USP). Um algoritmo genético monta o plano
> diário de voos entre 14 aeroportos brasileiros com até 400 aeronaves de 200 lugares e aloca
> cerca de 242 mil passageiros por dia a esses voos, com escalas quando preciso. O objetivo é
> atender o máximo de passageiros no menor tempo total de viagem.

## Problem

Given:

- **14 airports** and the flight time between every pair (`TAB_TV`, in multiples of 60 min);
- the **daily origin–destination demand** (`TAB_OD`, ~242,000 passengers);
- a fleet of **up to 400 aircraft** with **200 seats** each;
- departures on the hour, **from 06:00 to 21:00**, and a minimum connection time of **60 min**,

find a set of flights (which aircraft flies which leg, and when) and an assignment of passengers
to those flights that **serves as many passengers as possible while minimising total travel time**.
Direct flights are preferred over connections. The full statement is in
[`docs/assignment.pdf`](docs/assignment.pdf).

## Approach

### Problem model

All times are integer minutes since 00:00; every flight departs and lands on the hour.

| Concept | Code | Assignment table |
| --- | --- | --- |
| Airports, flight times, demand | `Network` (loaded from `src/flight_planning/data/*.csv`) | `TAB_TV`, `TAB_OD` |
| Every flight that *could* be flown | `SpaceTimeGraph`, `FlightSlot` (2,912 slots) | `TAB_MV` cells |
| Aircraft | `Aircraft`, `make_fleet()` (`A001`…`A400`) | `aeronaveAAA` |
| A slot flown by an aircraft | `Flight` (`V0001`…) | `TAB_AV` |
| Passenger and their flights | `Passenger`, `Itinerary` | `TAB_AP` |
| Daily plan and its views | `DailyPlan.flights`, `.by_aircraft()`, `.flight_map()` | `TAB_PV`, `TAB_MV` |
| Passengers on each flight | `PassengerAllocation.loads` | `TAB_AV` `#passag` |
| Each passenger's flights | `PassengerAllocation.passenger_table()` | `TAB_AP` |

The **space-time graph** has a node for every `(airport, time)` pair. A flight arc joins
`(origin, t)` to `(destination, t + flight time)`, and a ground arc means waiting at an
airport. An aircraft's day and a passenger's trip are both paths in this graph, so the
genetic algorithm only has to choose which flight arcs are flown and by which aircraft.
`DailyPlan.violations()` checks that a plan is consistent: real slots only, departures between
06:00 and 21:00, at most 400 aircraft, and continuous aircraft routes with a 60-minute
turnaround (`ProblemConfig.min_turnaround`, a modelling choice; passenger connections use the
60 minutes given in the statement).

```python
from flight_planning import DailyPlan, Network, SpaceTimeGraph

network = Network.default()
graph = SpaceTimeGraph(network)
plan = DailyPlan.from_routes(
    {"A001": [graph.slot("MA", "BE", 6 * 60), graph.slot("BE", "SA", 10 * 60)]}
)
print(*plan.flights, sep="\n")
# V0001 [A001] MA>>BE 06:00-08:00
# V0002 [A001] BE>>SA 10:00-13:00
assert plan.is_valid(network)
```

### Passenger allocation

`allocate_passengers(plan, network)` routes the whole demand onto the flights of a plan. The
genetic algorithm calls it for every individual, so it is a fast, deterministic **greedy
heuristic** (about 20 ms for a 1,500-flight day) rather than an exact optimiser. It works in
three rounds, following the priority in the statement:

1. **Direct flights.** Each origin–destination pair fills the direct flights on its route.
2. **One connection.** Remaining passengers take `origin → hub → destination` itineraries.
3. **Two connections.** Whoever is still waiting takes `origin → hub → hub → destination`.

In rounds 2 and 3, itineraries are booked **shortest travel time first** across all pairs,
always with at least 60 min between landing and the next take-off. Instead of listing every
combination of flights (millions for three legs), each round keeps one candidate per *anchor*
flight, completes it with the best legs that still have free seats, and keeps the candidates
in a priority queue that is re-evaluated lazily as seats run out. Passengers are handled in
blocks of the same itinerary (`PassengerGroup`); individual boarding passes for `TAB_AP` are
generated on demand. The maximum number of connections is `ProblemConfig.max_connections`
(2 by default).

```python
from flight_planning import allocate_passengers

plan = DailyPlan.from_routes(
    {
        "A001": [graph.slot("MA", "BR", 6 * 60), graph.slot("BR", "MA", 10 * 60)],
        "A002": [graph.slot("BR", "SP", 10 * 60)],
    }
)
allocation = allocate_passengers(plan, network)
print(*allocation.groups, sep="\n")
#  200 x MA>>BR [V0001]
#  200 x BR>>MA [V0002]
#  200 x BR>>SP [V0003]
print(allocation.served, allocation.seat_occupancy, allocation.mean_travel_time)
# 600 1.0 160.0
assert allocation.is_valid(network)
```

`PassengerAllocation` also reports the unserved passengers per pair, the total travel time and
the passengers per number of connections: the numbers the fitness function will be built on.

> 🚧 The chromosome encoding, fitness function and genetic operators will be described here
> as they are implemented.

## Project layout

```text
.
├── src/flight_planning/   # library code (typed, installable package)
│   └── data/              # input tables TAB_TV and TAB_OD as CSV
├── tests/                 # pytest test suite
├── docs/                  # assignment statement and supporting material
└── .github/workflows/     # CI: lint, type-check and tests on Python 3.11–3.13
```

## Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

## Development

```bash
ruff check .            # lint
ruff format .           # format
mypy                    # static type-check
pytest                  # run tests with coverage
```

CI runs the same checks on every push to `main` and on every pull request.

## License

[MIT](LICENSE) © Victor Kazunori Moreira Yoshioka
