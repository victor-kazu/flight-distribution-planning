"""Genetic algorithm for planning Brazilian domestic flights and allocating passengers."""

from importlib.metadata import PackageNotFoundError, version

from flight_planning.allocation import (
    PassengerAllocation,
    PassengerGroup,
    allocate_passengers,
)
from flight_planning.chromosome import Chromosome, Leg, Route
from flight_planning.config import ProblemConfig, format_time
from flight_planning.entities import (
    Aircraft,
    Flight,
    Itinerary,
    Passenger,
    iter_passengers,
    make_fleet,
)
from flight_planning.fitness import Evaluation, FitnessEvaluator, FitnessWeights, Individual
from flight_planning.ga import GAParameters, GAResult, GenerationStats, GeneticAlgorithm
from flight_planning.network import Airport, Network
from flight_planning.operators import (
    Mutation,
    OnePointCrossover,
    UniformCrossover,
    repair,
)
from flight_planning.plan import DailyPlan
from flight_planning.population import RouteSampler, initial_population
from flight_planning.selection import (
    RankSelection,
    RouletteSelection,
    Selection,
    TournamentSelection,
    elites,
    rank_population,
)
from flight_planning.space_time import FlightSlot, SpaceTimeGraph

try:
    __version__ = version("flight-distribution-planning")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled checkout
    __version__ = "0.0.0"

__all__ = [
    "Aircraft",
    "Airport",
    "Chromosome",
    "DailyPlan",
    "Evaluation",
    "FitnessEvaluator",
    "FitnessWeights",
    "Flight",
    "FlightSlot",
    "GAParameters",
    "GAResult",
    "GenerationStats",
    "GeneticAlgorithm",
    "Individual",
    "Itinerary",
    "Leg",
    "Mutation",
    "Network",
    "OnePointCrossover",
    "Passenger",
    "PassengerAllocation",
    "PassengerGroup",
    "ProblemConfig",
    "RankSelection",
    "RouletteSelection",
    "Route",
    "RouteSampler",
    "Selection",
    "SpaceTimeGraph",
    "TournamentSelection",
    "UniformCrossover",
    "__version__",
    "allocate_passengers",
    "elites",
    "format_time",
    "initial_population",
    "iter_passengers",
    "make_fleet",
    "rank_population",
    "repair",
]
