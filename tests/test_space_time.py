from flight_planning import Network, ProblemConfig, SpaceTimeGraph


def test_graph_has_2912_slots(graph: SpaceTimeGraph) -> None:
    # 14 origins x 13 destinations x 16 departure times, as stated in the assignment.
    assert len(graph) == 2912


def test_slot_times(graph: SpaceTimeGraph) -> None:
    slot = graph.slot("MA", "PA", 21 * 60)
    assert slot.duration == 360
    assert slot.arrival == 27 * 60  # lands at 03:00 the next day
    assert str(slot) == "MA>>PA 21:00-03:00+1"


def test_slots_are_sorted_by_departure(graph: SpaceTimeGraph) -> None:
    departures = [slot.departure for slot in graph.slots]
    assert departures == sorted(departures)


def test_departures_respect_not_before(graph: SpaceTimeGraph) -> None:
    later = graph.departures("SP", not_before=20 * 60)
    assert {slot.departure for slot in later} == {20 * 60, 21 * 60}
    assert all(slot.origin == "SP" for slot in later)
    assert len(graph.departures("SP")) == 13 * 16
    assert graph.departures("SP", not_before=22 * 60) == ()


def test_smaller_window(network: Network) -> None:
    config = ProblemConfig(first_departure=8 * 60, last_departure=9 * 60)
    graph = SpaceTimeGraph(network, config)
    assert len(graph) == 14 * 13 * 2


def test_nodes_cover_departures_and_arrivals(graph: SpaceTimeGraph) -> None:
    nodes = graph.nodes()
    assert ("SP", 6 * 60) in nodes
    assert ("PA", 27 * 60) in nodes  # MA>>PA at 21:00
    assert nodes == sorted(nodes, key=lambda n: (n[1], graph.network.codes.index(n[0])))
