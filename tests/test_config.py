import pytest

from flight_planning import ProblemConfig, format_time


def test_defaults_match_assignment() -> None:
    config = ProblemConfig()
    assert config.fleet_size == 400
    assert config.aircraft_capacity == 200
    assert config.min_connection == 60
    assert config.max_connections == 2
    assert list(config.departure_times) == [hour * 60 for hour in range(6, 22)]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fleet_size": 0},
        {"aircraft_capacity": -1},
        {"first_departure": 600, "last_departure": 540},
        {"first_departure": 390},
        {"min_connection": 30},
        {"min_turnaround": -60},
        {"max_connections": -1},
        {"max_connections": 3},
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ProblemConfig(**kwargs)


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [(0, "00:00"), (6 * 60, "06:00"), (21 * 60 + 30, "21:30"), (27 * 60, "03:00+1")],
)
def test_format_time(minutes: int, expected: str) -> None:
    assert format_time(minutes) == expected
