import re

import flight_planning


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", flight_planning.__version__)
