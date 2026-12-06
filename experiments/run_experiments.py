"""Run the experiments of the report and draw its figures.

Usage (from the repository root)::

    pip install matplotlib
    python experiments/run_experiments.py                # main run, 5 seeds, 3 values of pm
    python experiments/run_experiments.py --seeds 0 --compare-pm   # main run only

Everything goes to ``results/``: PNG figures (labels in Portuguese, for the slides and the
report), ``summary.json`` with the headline numbers, ``consistency.txt`` with the checks and
``seeds.csv`` / ``mutation_rates.csv`` with the comparisons. Extra runs go to worker
processes, so the whole thing takes about as long as one or two runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from flight_planning.allocation import PassengerAllocation, allocate_passengers  # noqa: E402
from flight_planning.ga import GAParameters, GAResult, GeneticAlgorithm  # noqa: E402
from flight_planning.network import Network  # noqa: E402
from flight_planning.plan import DailyPlan  # noqa: E402
from flight_planning.space_time import SpaceTimeGraph  # noqa: E402

# Reference categorical palette (validated for colour-blind readers), plus text inks.
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, TEXT_2 = "#191919", "#666666"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
    }
)
THOUSANDS = FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))


def pt(value: float, decimals: int = 0) -> str:
    """Format a number the Brazilian way: 1.234,5."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


# ----------------------------------------------------------------------------- runs


def run(graph: SpaceTimeGraph, seed: int, args: argparse.Namespace) -> GAResult:
    parameters = GAParameters(
        population_size=args.population,
        generations=args.generations,
        crossover_rate=args.pc,
        mutation_rate=args.pm,
        seed=seed,
    )
    result = GeneticAlgorithm(graph, parameters).run()
    best = result.best.evaluation
    print(
        f"seed {seed}: F {result.history[0].best:.5f} -> {best.fitness:.5f}  "
        f"served={best.served:,}  flights={best.flights:,}  "
        f"({result.history[-1].elapsed:.1f}s)"
    )
    return result


def run_summary(seed: int, pm: float, args: argparse.Namespace) -> dict:
    """Run in a worker process; return only plain numbers (cheap to send back)."""
    args = argparse.Namespace(**{**vars(args), "pm": pm})
    result = run(SpaceTimeGraph(Network.default()), seed, args)
    ev = result.best.evaluation
    return {
        "seed": seed,
        "pm": pm,
        "best": [s.best for s in result.history],
        "mean": [s.mean for s in result.history],
        "initial_best": result.history[0].best,
        "final_best": ev.fitness,
        "served": ev.served,
        "flights": ev.flights,
        "mean_travel_time_min": ev.mean_travel_time,
        "occupancy": ev.occupancy,
        "runtime_s": result.history[-1].elapsed,
    }


# ----------------------------------------------------------------------------- checks


def consistency_report(
    plan: DailyPlan, allocation: PassengerAllocation, network: Network, graph: SpaceTimeGraph
) -> tuple[list[str], dict[str, int]]:
    config = graph.config
    plan_problems = plan.violations(network, config)
    allocation_problems = allocation.violations(network, config)
    routes = plan.by_aircraft()
    breaks = sum(
        1
        for flights in routes.values()
        for previous, following in zip(flights, flights[1:])
        if following.origin != previous.destination
    )
    over_capacity = sum(1 for load in allocation.loads.values() if load > config.aircraft_capacity)
    demand = sum(network.demands.values())
    counts = {
        "plan_violations": len(plan_problems),
        "allocation_violations": len(allocation_problems),
        "route_continuity_breaks": breaks,
        "flights_over_capacity": over_capacity,
        "aircraft_used": len(routes),
        "fleet_size": config.fleet_size,
        "demand": demand,
        "served": allocation.served,
        "unserved": allocation.total_unserved,
        "served_plus_unserved_equals_demand": int(
            allocation.served + allocation.total_unserved == demand
        ),
    }
    lines = [
        "Consistency checks of the best plan",
        "===================================",
        f"DailyPlan.violations (slots, fleet, turnaround >= {config.min_turnaround} min): "
        f"{len(plan_problems)}",
        f"Aircraft route continuity breaks (lands at A, next leaves B != A): {breaks}",
        f"Aircraft used: {len(routes)} of {config.fleet_size}",
        f"PassengerAllocation.violations (connections >= {config.min_connection} min, "
        f"<= {config.max_connections} connections, capacity, served+unserved=demand): "
        f"{len(allocation_problems)}",
        f"Flights over capacity ({config.aircraft_capacity} seats): {over_capacity}",
        f"Passengers: demand {demand:,}, served {allocation.served:,}, "
        f"unserved {allocation.total_unserved:,}",
    ]
    for problem in (plan_problems + allocation_problems)[:50]:
        lines.append(f"  - {problem}")
    lines.append("RESULT: " + ("OK" if not plan_problems and not allocation_problems else "FAIL"))
    return lines, counts


# ----------------------------------------------------------------------------- figures


def fig_convergence(result: GAResult, path: Path) -> None:
    gens = [s.generation for s in result.history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(gens, [s.best for s in result.history], color=BLUE, lw=2, label="Melhor")
    ax.plot(gens, [s.mean for s in result.history], color=ORANGE, lw=2, label="Média")
    ax.plot(gens, [s.worst for s in result.history], color=AQUA, lw=2, label="Pior")
    ax.set(xlabel="Geração", ylabel="Fitness F", title="Convergência do fitness (semente 0)")
    ax.set_xlim(0, gens[-1])
    ax.legend(loc="lower right")
    last = result.history[-1]
    ax.annotate(
        f"F = {pt(last.best, 4)}",
        (last.generation, last.best),
        xytext=(-10, -18),
        textcoords="offset points",
        ha="right",
        color=TEXT,
    )
    fig.savefig(path)
    plt.close(fig)


def fig_occupancy(allocation: PassengerAllocation, path: Path) -> None:
    capacity = allocation.capacity
    occupancy = [100 * load / capacity for load in allocation.loads.values()]
    mean = statistics.fmean(occupancy)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts, edges, _ = ax.hist(occupancy, bins=range(0, 105, 5), color=BLUE,
                               edgecolor="white", linewidth=2)
    for count, left_edge in zip(counts, edges):
        if count:
            ax.text(left_edge + 2.5, count, pt(count), ha="center", va="bottom", color=TEXT,
                    fontsize=9)
    ax.axvline(mean, color=TEXT, lw=1.5, ls="--")
    ax.text(mean - 1, ax.get_ylim()[1] * 0.92, f"média {pt(mean, 1)}%", ha="right", color=TEXT)
    full = sum(1 for load in allocation.loads.values() if load == capacity)
    ax.set(
        xlabel="Ocupação do voo (% dos 200 assentos)",
        ylabel="Número de voos",
        title=f"Ocupação dos {pt(len(occupancy))} voos ({pt(full)} lotados)",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_flight_time(plan: DailyPlan, fleet_size: int, path: Path) -> list[float]:
    hours: dict[str, float] = defaultdict(float)
    for flight in plan.flights:
        hours[flight.aircraft_id] += flight.duration / 60
    values = list(hours.values()) + [0.0] * (fleet_size - len(hours))
    mean = statistics.fmean(values)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = int(max(values)) + 2
    ax.hist(values, bins=range(0, top + 1), color=AQUA, edgecolor="white", linewidth=2)
    ax.axvline(mean, color=TEXT, lw=1.5, ls="--")
    ax.text(0.98, 0.92, f"média {pt(mean, 1)} h por aeronave", transform=ax.transAxes,
            ha="right", color=TEXT)
    ax.set_xlim(0, top)
    ax.set(
        xlabel="Tempo de voo da aeronave no dia (h)",
        ylabel="Número de aeronaves",
        title=f"Tempo de voo das {fleet_size} aeronaves (total {pt(sum(values))} h)",
    )
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)
    return values


def fig_aircraft_occupancy(plan: DailyPlan, allocation: PassengerAllocation, path: Path) -> None:
    seats: Counter[str] = Counter()
    taken: Counter[str] = Counter()
    for flight in plan.flights:
        seats[flight.aircraft_id] += allocation.capacity
        taken[flight.aircraft_id] += allocation.loads.get(flight.id, 0)
    values = [100 * taken[a] / seats[a] for a in seats]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=range(0, 105, 5), color=ORANGE, edgecolor="white", linewidth=2)
    mean = statistics.fmean(values)
    ax.axvline(mean, color=TEXT, lw=1.5, ls="--")
    ax.text(mean - 1, ax.get_ylim()[1] * 0.92, f"média {pt(mean, 1)}%", ha="right", color=TEXT)
    ax.set(
        xlabel="Ocupação média da aeronave no dia (% dos assentos oferecidos)",
        ylabel="Número de aeronaves",
        title=f"Ocupação por aeronave ({len(values)} aeronaves em uso)",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_passengers(allocation: PassengerAllocation, network: Network, path: Path) -> None:
    by_origin: dict[str, Counter[int]] = defaultdict(Counter)
    for group in allocation.groups:
        by_origin[group.pair[0]][group.itinerary.connections] += group.size
    unserved: Counter[str] = Counter()
    for (origin, _), count in allocation.unserved.items():
        unserved[origin] += count
    demand: Counter[str] = Counter()
    for (origin, _), count in network.demands.items():
        demand[origin] += count
    airports = sorted(demand, key=demand.get)
    layers = [
        ("Voo direto", BLUE, lambda a: by_origin[a][0]),
        ("1 conexão", ORANGE, lambda a: by_origin[a][1]),
        ("2 conexões", AQUA, lambda a: by_origin[a][2]),
        ("Não atendidos", GRAY, lambda a: unserved[a]),
    ]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    left = [0] * len(airports)
    for label, color, value in layers:
        widths = [value(a) for a in airports]
        if not any(widths):
            continue
        ax.barh(airports, widths, left=left, color=color, label=label,
                edgecolor="white", linewidth=1, height=0.7)
        left = [l + w for l, w in zip(left, widths)]
    for y, airport in enumerate(airports):
        served = sum(by_origin[airport].values())
        if served == demand[airport]:
            continue
        ax.text(left[y] + 500, y, f"{100 * served / demand[airport]:.0f}%".replace(".", ","),
                va="center", color=TEXT, fontsize=9)
    total = allocation.served
    ax.set(
        xlabel="Passageiros por dia (por aeroporto de origem)",
        title=f"Passageiros atendidos: {pt(total)} de {pt(sum(demand.values()))} "
        f"({100 * total / sum(demand.values()):.1f}%)".replace(".0%", "%"),
    )
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_seeds(runs: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
               "#ec4647"]
    for index, item in enumerate(runs):
        ax.plot(range(len(item["best"])), item["best"], color=palette[index % len(palette)],
                lw=2, label=f"semente {item['seed']}")
    ax.set(xlabel="Geração", ylabel="Melhor fitness F",
           title=f"Melhor fitness por geração em {len(runs)} sementes")
    ax.legend(loc="lower right", ncol=2)
    fig.savefig(path)
    plt.close(fig)


def fig_mutation(runs: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for color, item in zip([AQUA, BLUE, ORANGE], runs):
        ax.plot(range(len(item["best"])), item["best"], color=color, lw=2,
                label=f"pm = {pt(item['pm'], 3).rstrip('0')}  (F final {pt(item['final_best'], 4)})")
    ax.set(xlabel="Geração", ylabel="Melhor fitness F",
           title="Efeito da taxa de mutação pm (semente 0)")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def write_runs_csv(runs: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "pm", "initial_best", "final_best", "served", "flights",
                         "mean_travel_time_min", "occupancy", "runtime_s"])
        for r in runs:
            writer.writerow([r["seed"], r["pm"], f"{r['initial_best']:.5f}",
                             f"{r['final_best']:.5f}", r["served"], r["flights"],
                             f"{r['mean_travel_time_min']:.1f}", f"{r['occupancy']:.4f}",
                             f"{r['runtime_s']:.1f}"])


# ----------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--pc", type=float, default=0.9)
    parser.add_argument("--pm", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--compare-pm", type=float, nargs="*", default=[0.001, 0.05],
                        help="extra mutation rates tried with the first seed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    network = Network.default()
    graph = SpaceTimeGraph(network)
    main_seed = args.seeds[0]
    with ProcessPoolExecutor(args.workers) as pool:
        seed_jobs = [pool.submit(run_summary, seed, args.pm, args) for seed in args.seeds[1:]]
        pm_jobs = [pool.submit(run_summary, main_seed, pm, args) for pm in args.compare_pm]
        main = run(graph, main_seed, args)  # in this process: we need the full best plan
        seed_runs = [job.result() for job in seed_jobs]
        pm_runs = [job.result() for job in pm_jobs]
    main_summary = {
        "seed": main_seed, "pm": args.pm,
        "best": [s.best for s in main.history], "mean": [s.mean for s in main.history],
        "initial_best": main.history[0].best, "final_best": main.best.fitness,
        "served": main.best.evaluation.served, "flights": main.best.evaluation.flights,
        "mean_travel_time_min": main.best.evaluation.mean_travel_time,
        "occupancy": main.best.evaluation.occupancy, "runtime_s": main.history[-1].elapsed,
    }
    seed_runs.insert(0, main_summary)

    plan = main.best.chromosome.decode(graph)
    allocation = allocate_passengers(plan, network, graph.config)
    lines, counts = consistency_report(plan, allocation, network, graph)
    (args.out / "consistency.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig_convergence(main, args.out / "fig1_convergencia.png")
    fig_occupancy(allocation, args.out / "fig2_ocupacao_voos.png")
    hours = fig_flight_time(plan, graph.config.fleet_size, args.out / "fig3_tempo_voo_aeronaves.png")
    fig_aircraft_occupancy(plan, allocation, args.out / "fig4_ocupacao_aeronaves.png")
    fig_passengers(allocation, network, args.out / "fig5_passageiros_atendidos.png")
    if len(seed_runs) > 1:
        fig_seeds(seed_runs, args.out / "fig6_sementes.png")
    if pm_runs:
        fig_mutation(sorted([main_summary, *pm_runs], key=lambda r: r["pm"]),
                     args.out / "fig7_taxa_mutacao.png")
        write_runs_csv(sorted([main_summary, *pm_runs], key=lambda r: r["pm"]),
                       args.out / "mutation_rates.csv")

    best = main.best.evaluation
    summary = {
        "parameters": {"population": args.population, "generations": args.generations,
                       "pc": args.pc, "pm": args.pm, "seed": main_seed},
        "initial_best_fitness": main.history[0].best,
        "final_best_fitness": best.fitness,
        "service": best.service,
        "time_efficiency": best.time_efficiency,
        "occupancy": best.occupancy,
        "served": best.served,
        "unserved": best.unserved,
        "flights": best.flights,
        "aircraft_used": best.aircraft_used,
        "flight_hours_total": sum(hours),
        "flight_hours_mean_per_aircraft": statistics.fmean(hours),
        "mean_travel_time_min": best.mean_travel_time,
        "passengers_by_connections": allocation.passengers_by_connections(),
        "runtime_s": main.history[-1].elapsed,
        "consistency": counts,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_runs_csv(seed_runs, args.out / "seeds.csv")
    finals = [r["final_best"] for r in seed_runs]
    if len(finals) > 1:
        summary["seeds_final_best_mean"] = statistics.fmean(finals)
        summary["seeds_final_best_stdev"] = statistics.stdev(finals)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFigures and tables written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
