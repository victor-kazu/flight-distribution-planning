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

### Chromosome encoding

A **chromosome** is one candidate daily plan. It has **one gene per aircraft** (400 by
default), and each gene is a `Route`: the airport where the aircraft starts the day plus a list
of `Leg(destination, wait)` instructions, "fly to `destination` after waiting `wait` extra
hours on the ground". Departure times are not stored; a **decoder** derives them by walking
the space-time graph:

1. the aircraft is ready at its start airport at 06:00;
2. each leg takes off at *ready + wait* and lands after the `TAB_TV` flight time;
3. the aircraft is ready again 60 min (`min_turnaround`) after landing.

A leg to the airport the aircraft is already at, or one that would take off after 21:00, is
simply not expressed (an *intron*). As a result **every chromosome decodes to a valid
`DailyPlan`**, so crossover and mutation can recombine genes freely without repair steps or
penalties for infeasible plans.

```python
from flight_planning import Chromosome, Leg, Route

chromosome = Chromosome((Route("MA", (Leg("BE"), Leg("SA", wait=1))), Route("SP")))
print(chromosome.describe(graph, aircraft=range(2)))
# A001: MA > BE > SA+1h
#       -> MA>>BE 06:00, BE>>SA 10:00
# A002: SP
#       -> stays on the ground
plan = chromosome.decode(graph)  # DailyPlan, ready for allocate_passengers()
```

### Initial population

`initial_population(graph, size, rng)` draws the first generation with two `RouteSampler`s.
Each route keeps receiving legs until the day is full, with a 25 % chance of waiting 1–3 extra
hours before a leg:

- **demand-guided** (half of the population by default): start airports and destinations are
  drawn in proportion to `TAB_OD`, so busy routes such as SP–RJ get more flights;
- **uniform** (the other half): every airport is equally likely, which keeps diversity.

On ten 400-aircraft individuals per sampler (seed 1):

| Sampler | Passengers served | Flights | Seat occupancy | Mean travel time |
| --- | ---: | ---: | ---: | ---: |
| uniform | 204,280 (84 %) | 1,541 | 70 % | 185 min |
| demand-guided | 239,250 (99 %) | 1,657 | 75 % | 170 min |

### Fitness

The assignment asks to *serve as many passengers as possible in the shortest time* and to
*evaluate aircraft occupancy*. `FitnessEvaluator` decodes a chromosome, allocates the
passengers and combines three scores between 0 and 1:

| Score | Definition | Why |
| --- | --- | --- |
| service `S` | passengers served / demand | main goal |
| time efficiency `T` | direct-flight time of served passengers / their actual travel time | connections and long waits cost time |
| occupancy `O` | seats taken / seats offered | avoids flights that carry almost nobody |

**F = 0.80 S + 0.15 T + 0.05 O** (`FitnessWeights`, configurable; weights add up to 1, so
`F` is in [0, 1]). With these weights the algorithm never trades passengers for occupancy:
dropping a flight only raises `F` if it carries fewer than about six passengers who cannot
travel otherwise. Each `Evaluation` also keeps the raw numbers used in the charts (served,
mean travel time, flights, aircraft used, flight hours, passengers by connections), and the
evaluator caches results so that elite individuals are not re-evaluated.

On the 20-individual initial population (seed 1), the guided half averages
F = 0.972 (S 98.9 %, T 95.7 %, O 75.1 %) and the uniform half F = 0.848 (S 84.3 %, T 92.7 %,
O 70.2 %). Scoring the 20 individuals takes about 0.25 s.

### Selection

Individuals are ranked by fitness (`rank_population`). The best ones pass unchanged to the
next generation (**elitism**, `elites`), and parents for crossover are drawn with replacement
by one of three strategies. Expected copies of the best and worst individual in 20 draws, on
the population above:

| Strategy | Best | Worst | Note |
| --- | ---: | ---: | --- |
| `RouletteSelection()` | 1.08 | 0.91 | fitness-proportional; values too close to discriminate |
| `RankSelection(pressure=1.5)` | 1.50 | 0.50 | linear ranking, pressure set directly |
| `TournamentSelection(size=2)` | 1.95 | 0.05 | |
| `TournamentSelection(size=3)` | 2.85 | 0.003 | **default** |

Tournament selection is the default: it depends only on the ranking (not on how close the
fitness values are), its pressure is tuned with one integer, and it needs no global
normalisation. All strategies expose `probabilities()`, so they can be compared in the
experiments.

### Crossover and mutation

Both operators work on whole genes, and a gene is the full day of one aircraft, so every child
is a feasible plan without penalties:

- **`UniformCrossover`** (default): for each aircraft, child 1 takes the route of parent A or
  B by a coin flip and child 2 takes the other one. Routes are never cut in the middle, so
  they stay continuous in space and time. `OnePointCrossover` (cut the list of aircraft at
  one index and swap the tails) is also available.
- **`Mutation`**: each route of a child is mutated with probability `pm` (default 0.01, about
  four of 400 aircraft per child) by one of four local changes, chosen at random:
  `change_destination` (one leg goes to another airport, drawn by demand),
  `shift_wait` (one leg departs an hour earlier or later), `regrow_tail` (keep the morning,
  redraw the rest of the day) and `change_start` (new overnight airport, new day).
  After the change, **`repair`** drops the legs that are no longer flown (introns) and fills
  the end of the day with new legs, so a mutated aircraft does not stand idle.

### Evolutionary loop

`GeneticAlgorithm` runs a **generational GA with elitism**: score the population, copy the
`elite_count` best individuals, then fill the next generation with children made by
tournament selection, crossover (probability `pc`) and mutation (`pm`). It stops after
`generations` or when the best fitness has not improved for `patience` generations, and
records the best, mean and worst fitness of every generation.

```bash
python -m flight_planning --population 30 --generations 50 --pc 0.9 --pm 0.01 --seed 0
# gen   0  best=0.97828  mean=0.90891  worst=0.83122  served=240,900  (0.5s)
# gen  10  best=0.98317  mean=0.98033  worst=0.97488  served=242,000  (3.6s)
# gen  50  best=0.98693  mean=0.98659  worst=0.98602  served=242,000  (12.1s)
#
# Best plan after 50 generations:
# F=0.9869 (S=100.00%, T=99.50%, O=75.36%) served=242,000 flights=1,619 mean trip=164 min
```

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `population_size` | 30 | individuals per generation |
| `generations` | 50 | most generations |
| `crossover_rate` (`pc`) | 0.9 | chance a pair of parents is recombined |
| `mutation_rate` (`pm`) | 0.01 | chance each aircraft route of a child is mutated |
| `elite_count` | 2 | best individuals kept unchanged |
| `tournament_size` (`k`) | 3 | contestants per tournament |

## Experiments

`experiments/run_experiments.py` runs the GA with the chosen parameters (population 30,
50 generations, pc 0.9, pm 0.01), checks the best plan and draws the figures used in the
slides and the report (labels in Portuguese). Five seeds and two other mutation rates run in
parallel worker processes.

```bash
pip install matplotlib
python experiments/run_experiments.py   # writes figures and tables to results/
```

Results of the run committed in [`docs/figures/`](docs/figures):

| Metric (seed 0) | Value |
|---|---|
| Best fitness F, generation 0 -> 50 | 0.9783 -> 0.9869 |
| Passengers served | 242,000 of 242,000 (240,000 direct, 2,000 with 1 connection) |
| Flights / aircraft used | 1,619 / 400 |
| Mean passenger trip | 164 min |
| Seat occupancy | 75.4% (1,174 full flights, 353 empty repositioning flights) |
| Flight time per aircraft | 11.1 h on average, 4,458 h in total |
| Consistency checks | 0 violations (routes, turnaround, connections, capacity, demand) |

Across seeds 0-4 the final F is 0.9868 +/- 0.0002 and every run serves all passengers. With
seed 0, pm = 0.001 / 0.01 / 0.05 end at F = 0.9871 / 0.9869 / 0.9863.

![Convergence](docs/figures/fig1_convergencia.png)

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
