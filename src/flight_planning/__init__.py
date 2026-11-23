"""Genetic algorithm for planning Brazilian domestic flights and allocating passengers."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("flight-distribution-planning")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled checkout
    __version__ = "0.0.0"

__all__ = ["__version__"]
