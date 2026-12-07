"""Command line entry point: ``python -m flight_planning`` runs the genetic algorithm.

Example::

    python -m flight_planning --population 30 --generations 50 --pc 0.9 --pm 0.01 --seed 1
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from flight_planning.ga import GAParameters, GeneticAlgorithm
from flight_planning.network import Network
from flight_planning.space_time import SpaceTimeGraph


def build_parser() -> argparse.ArgumentParser:
    defaults = GAParameters()
    parser = argparse.ArgumentParser(
        prog="python -m flight_planning",
        description="Plan Brazilian domestic flights with a genetic algorithm.",
    )
    parser.add_argument("--population", type=int, default=defaults.population_size)
    parser.add_argument("--generations", type=int, default=defaults.generations)
    parser.add_argument("--pc", type=float, default=defaults.crossover_rate, help="crossover rate")
    parser.add_argument(
        "--pm", type=float, default=defaults.mutation_rate, help="per-aircraft mutation rate"
    )
    parser.add_argument("--elite", type=int, default=defaults.elite_count)
    parser.add_argument("--tournament", type=int, default=defaults.tournament_size)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    parameters = GAParameters(
        population_size=args.population,
        generations=args.generations,
        crossover_rate=args.pc,
        mutation_rate=args.pm,
        elite_count=args.elite,
        tournament_size=args.tournament,
        patience=args.patience,
        seed=args.seed,
    )
    graph = SpaceTimeGraph(Network.default())
    result = GeneticAlgorithm(graph, parameters).run(callback=print)
    print(f"\nBest plan after {result.generations} generations:\n{result.best.evaluation}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
