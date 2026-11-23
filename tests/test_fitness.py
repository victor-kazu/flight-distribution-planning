import math
import random

import pytest

from flight_planning import (
    Chromosome,
    DailyPlan,
    Evaluation,
    FitnessEvaluator,
    FitnessWeights,
    Leg,
    Network,
    ProblemConfig,
    Route,
    SpaceTimeGraph,
    allocate_passengers,
    initial_population,
)


@pytest.fixture(scope="module")
def small_graph(network: Network) -> SpaceTimeGraph:
    return SpaceTimeGraph(network, ProblemConfig(fleet_size=30))


def test_empty_plan_scores_zero(graph: SpaceTimeGraph, network: Network) -> None:
    evaluation = FitnessEvaluator(graph)(Chromosome((Route("SP"),)))
    assert evaluation.fitness == 0
    assert evaluation.served == 0
    assert evaluation.unserved == network.total_demand
    assert evaluation.flights == evaluation.aircraft_used == 0


def test_scores_of_a_hand_made_plan(graph: SpaceTimeGraph, network: Network) -> None:
    # A001 flies SP>>RJ and back, A002 flies MA>>BR: every seat is taken, all trips direct.
    chromosome = Chromosome((Route("SP", (Leg("RJ"), Leg("SP"))), Route("MA", (Leg("BR"),))))
    evaluation = FitnessEvaluator(graph)(chromosome)

    assert evaluation.served == 600
    assert evaluation.service == pytest.approx(600 / network.total_demand)
    assert evaluation.time_efficiency == 1  # nobody connects
    assert evaluation.occupancy == 1
    assert evaluation.fitness == pytest.approx(0.80 * 600 / network.total_demand + 0.15 + 0.05)
    assert evaluation.flights == 3
    assert evaluation.aircraft_used == 2
    assert evaluation.flight_hours == (60 + 60 + 180) / 60
    assert dict(evaluation.by_connections) == {0: 600}


def test_connections_lower_the_time_efficiency(graph: SpaceTimeGraph, network: Network) -> None:
    # Only MA>>SP passengers, and no direct flight for them: they connect in Brasilia.
    only_ma_sp = Network(network.airports, network.flight_times, {("MA", "SP"): 100})
    plan = DailyPlan.from_routes(
        {
            "A001": [graph.slot("MA", "BR", 6 * 60)],
            "A002": [graph.slot("BR", "SP", 10 * 60)],
        }
    )
    allocation = allocate_passengers(plan, only_ma_sp)
    evaluation = Evaluation.of(plan, allocation, only_ma_sp)
    assert allocation.passengers_by_connections() == {1: 100}
    # Direct MA>>SP takes 300 min; the trip takes 06:00 -> 12:00 = 360 min.
    assert evaluation.time_efficiency == pytest.approx(300 / 360)
    assert evaluation.mean_travel_time == 360


def test_evaluations_of_a_population_are_consistent(small_graph: SpaceTimeGraph) -> None:
    evaluator = FitnessEvaluator(small_graph)
    for individual in evaluator.score(initial_population(small_graph, 6, random.Random(5))):
        evaluation = individual.evaluation
        assert 0 < evaluation.fitness < 1
        for score in (evaluation.service, evaluation.time_efficiency, evaluation.occupancy):
            assert 0 < score <= 1
        assert sum(evaluation.by_connections.values()) == evaluation.served
        assert evaluation.served + evaluation.unserved == small_graph.network.total_demand
        assert "F=" in str(evaluation)


def test_weights_change_the_balance(small_graph: SpaceTimeGraph) -> None:
    chromosome = initial_population(small_graph, 1, random.Random(2))[0]
    base = FitnessEvaluator(small_graph)(chromosome)
    only_service = FitnessEvaluator(small_graph, FitnessWeights(1, 0, 0))(chromosome)
    assert only_service.fitness == pytest.approx(base.service)
    assert only_service.served == base.served


@pytest.mark.parametrize("weights", [(0.5, 0.5, 0.5), (1.2, -0.1, -0.1), (0.9, 0.0, 0.0)])
def test_invalid_weights_are_rejected(weights: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        FitnessWeights(*weights)


def test_default_weights_add_up_to_one() -> None:
    weights = FitnessWeights()
    assert math.isclose(weights.service + weights.travel_time + weights.occupancy, 1)


def test_cache_avoids_repeated_work(small_graph: SpaceTimeGraph) -> None:
    population = initial_population(small_graph, 3, random.Random(1))
    evaluator = FitnessEvaluator(small_graph, cache_size=2)

    first = evaluator(population[0])
    assert evaluator(population[0]) is first
    assert (evaluator.evaluations, evaluator.cache_hits) == (1, 1)

    evaluator(population[1])
    evaluator(population[2])  # evicts population[0], the least recently used
    evaluator(population[0])
    assert evaluator.evaluations == 4


def test_cache_can_be_disabled(small_graph: SpaceTimeGraph) -> None:
    chromosome = initial_population(small_graph, 1, random.Random(1))[0]
    evaluator = FitnessEvaluator(small_graph, cache_size=0)
    assert evaluator(chromosome) == evaluator(chromosome)
    assert (evaluator.evaluations, evaluator.cache_hits) == (2, 0)
    with pytest.raises(ValueError):
        FitnessEvaluator(small_graph, cache_size=-1)
