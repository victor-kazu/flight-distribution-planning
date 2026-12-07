"""Extra numbers and the evolution figure used in the critical analysis of the report.

Complements ``run_experiments.py`` (same default run, seed 0):

* evolution of the plan's numbers over the generations (``fig8_evolucao.png``);
* lower bounds of the problem and overnight balance of the fleet;
* what happens when the empty flights at the end of each aircraft's day are removed;
* baselines: random search with the same budget, no mutation, no crossover, 300 generations.

Usage: ``python experiments/report_analysis.py [output_dir]`` (default ``report/figures``).
"""

from __future__ import annotations

import math
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flight_planning.allocation import allocate_passengers
from flight_planning.entities import Flight
from flight_planning.fitness import Evaluation, FitnessEvaluator
from flight_planning.ga import GAParameters, GAResult, GeneticAlgorithm
from flight_planning.network import Network
from flight_planning.plan import DailyPlan
from flight_planning.population import initial_population
from flight_planning.space_time import SpaceTimeGraph


def draw_evolution(result: GAResult, path: Path) -> None:
    """Four small charts: the numbers of the best plan of every generation."""
    best = [stats.best_evaluation for stats in result.history]
    panels = [
        ("Passageiros atendidos", [e.served for e in best]),
        ("Tempo médio de viagem (min)", [e.mean_travel_time for e in best]),
        ("Passageiros com conexão", [e.served - e.by_connections[0] for e in best]),
        ("Número de voos", [e.flights for e in best]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 5.0), sharex=True)
    for axis, (title, values) in zip(axes.flat, panels, strict=True):
        axis.plot(values, color="#257de0", linewidth=2)
        axis.set_title(title, fontsize=11, loc="left", fontweight="bold")
        axis.grid(color="#e5e5e5")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(y=0.15)
        axis.set_xlim(0, len(values) - 1)
        axis.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}".replace(",", "."))
    for axis in axes[1]:
        axis.set_xlabel("Geração")
    figure.tight_layout()
    figure.savefig(path, dpi=200)


def overnight_imbalance(routes: Mapping[str, Sequence[Flight]]) -> int:
    """Aircraft that would have to be moved overnight to repeat the same plan tomorrow."""
    start = Counter(flights[0].origin for flights in routes.values())
    end = Counter(flights[-1].destination for flights in routes.values())
    return sum((start - end).values())


def main() -> None:
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "report/figures")
    output.mkdir(parents=True, exist_ok=True)
    network = Network.default()
    graph = SpaceTimeGraph(network)

    direct = {pair: math.ceil(network.demand(*pair) / 200) for pair in network.pairs()}
    hours = sum(n * network.flight_time(*pair) for pair, n in direct.items()) / 60
    print(f"All-direct lower bound: {sum(direct.values())} flights, {hours:.0f} flight hours")

    result = GeneticAlgorithm(graph, GAParameters()).run()
    draw_evolution(result, output / "fig8_evolucao.png")
    plan = result.best.chromosome.decode(graph)
    allocation = allocate_passengers(plan, network)
    routes = plan.by_aircraft()
    print("Best plan:", result.best.evaluation)
    print(f"Total passenger travel time: {allocation.total_travel_time / 60:,.0f} h")
    print("Flights per aircraft:", sorted(Counter(map(len, routes.values())).items()))
    print(
        "Last landing (hour):",
        sorted(Counter(r[-1].arrival // 60 for r in routes.values()).items()),
    )
    print("Cells of TAB_MV in use:", len(plan.flight_map()))
    print("Overnight imbalance:", overnight_imbalance(routes), "aircraft")
    for flight in routes["A001"]:
        print("  TAB_AV", flight, allocation.loads[flight.id])
    shown: set[int] = set()
    for passenger, trip in allocation.passenger_table(network):
        if trip is not None and trip.connections not in shown:
            shown.add(trip.connections)
            print("  TAB_AP", passenger, *trip.flights)

    trimmed = {}
    for aircraft, flights in routes.items():
        kept = list(flights)
        while kept and not allocation.loads[kept[-1].id]:
            kept.pop()
        trimmed[aircraft] = [flight.slot for flight in kept]
    short = DailyPlan.from_routes(trimmed)
    evaluation = Evaluation.of(short, allocate_passengers(short, network), network)
    print(f"Without {len(plan) - len(short)} empty flights at the end of the day:", evaluation)
    print(
        f"  {evaluation.flight_hours:.0f} flight hours, {short.aircraft_used} aircraft, "
        f"{len(short.violations(network))} violations, "
        f"overnight imbalance {overnight_imbalance(short.by_aircraft())}"
    )

    budget = result.history[-1].evaluations
    evaluator = FitnessEvaluator(graph, cache_size=0)
    sample = initial_population(graph, budget, random.Random(0), guided_fraction=1.0)
    best = max((evaluator(c) for c in sample), key=lambda e: e.fitness)
    print(f"Random search, {budget} guided plans:", best)
    for name, parameters in {
        "No mutation": GAParameters(mutation_rate=0),
        "No crossover": GAParameters(crossover_rate=0),
        "300 generations": GAParameters(generations=300),
    }.items():
        run = GeneticAlgorithm(graph, parameters).run()
        print(f"{name}:", run.best.evaluation, dict(run.best.evaluation.by_connections))


if __name__ == "__main__":
    main()
