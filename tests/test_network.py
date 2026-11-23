from pathlib import Path

import pytest

from flight_planning import Airport, Network

# Row totals printed in the assignment, used to check the CSV transcription.
FLIGHT_TIME_ROW_TOTALS = {
    "MA": 3060, "BE": 2700, "FO": 2580, "NA": 2580, "RE": 2280, "SA": 1980, "BR": 1980,
    "BH": 1860, "CI": 2400, "RJ": 2160, "SP": 1980, "CR": 2400, "FL": 2460, "PA": 3060,
}  # fmt: skip
DEMAND_ROW_TOTALS = {
    "MA": 12700, "BE": 12500, "FO": 14400, "NA": 12000, "RE": 16800, "SA": 17900, "BR": 27500,
    "BH": 13000, "CI": 9700, "RJ": 30500, "SP": 36100, "CR": 12700, "FL": 14300, "PA": 11900,
}  # fmt: skip
DEMAND_COLUMN_TOTALS = {
    "MA": 8300, "BE": 10800, "FO": 17600, "NA": 14500, "RE": 16300, "SA": 17900, "BR": 27400,
    "BH": 12700, "CI": 11400, "RJ": 30700, "SP": 36100, "CR": 14500, "FL": 11000, "PA": 12800,
}  # fmt: skip


def test_default_network_has_14_airports(network: Network) -> None:
    assert network.codes == tuple(FLIGHT_TIME_ROW_TOTALS)
    assert network.airport("SP").name == "Sao Paulo"
    assert len(list(network.pairs())) == 14 * 13


def test_flight_times_match_assignment_totals(network: Network) -> None:
    for origin, total in FLIGHT_TIME_ROW_TOTALS.items():
        row = sum(network.flight_time(origin, d) for d in network.codes if d != origin)
        assert row == total, origin


def test_flight_times_are_symmetric(network: Network) -> None:
    for origin, destination in network.pairs():
        assert network.flight_time(origin, destination) == network.flight_time(destination, origin)


def test_demand_matches_assignment_totals(network: Network) -> None:
    assert network.total_demand == 242_000
    for code in network.codes:
        assert sum(network.demand(code, d) for d in network.codes) == DEMAND_ROW_TOTALS[code]
        assert sum(network.demand(o, code) for o in network.codes) == DEMAND_COLUMN_TOTALS[code]


def test_demand_is_directional(network: Network) -> None:
    # Example from the statement: MA >> FO: 900 / FO >> MA: 600.
    assert network.demand("MA", "FO") == 900
    assert network.demand("FO", "MA") == 600
    assert network.demand("SP", "SP") == 0


def test_unknown_lookups_raise(network: Network) -> None:
    with pytest.raises(KeyError):
        network.airport("XX")
    with pytest.raises(KeyError):
        network.flight_time("SP", "SP")


def _tiny(times: dict[tuple[str, str], int], demand: dict[tuple[str, str], int]) -> Network:
    return Network([Airport("AA", "A"), Airport("BB", "B")], times, demand)


@pytest.mark.parametrize(
    ("times", "demand"),
    [
        ({("AA", "BB"): 60}, {}),  # missing BB->AA
        ({("AA", "BB"): 60, ("BB", "AA"): 90}, {}),  # not whole hours
        ({("AA", "BB"): 60, ("BB", "AA"): 0}, {}),  # zero flight time
        ({("AA", "BB"): 60, ("BB", "AA"): 60}, {("AA", "CC"): 5}),  # unknown airport
        ({("AA", "BB"): 60, ("BB", "AA"): 60}, {("AA", "BB"): -1}),  # negative demand
    ],
)
def test_invalid_tables_are_rejected(
    times: dict[tuple[str, str], int], demand: dict[tuple[str, str], int]
) -> None:
    with pytest.raises(ValueError):
        _tiny(times, demand)


def test_duplicate_airport_codes_are_rejected() -> None:
    with pytest.raises(ValueError):
        Network([Airport("AA", "A"), Airport("AA", "B")], {}, {})


def test_malformed_csv_row_is_rejected(tmp_path: Path) -> None:
    airports = tmp_path / "airports.csv"
    airports.write_text("code,name\nAA,A\nBB,B\n")
    times = tmp_path / "times.csv"
    times.write_text("o\\d,AA,BB\nAA,0,60\nBB,60\n")
    with pytest.raises(ValueError, match="row 'BB'"):
        Network.from_csv(airports, times, times)
