# Flight Distribution Planning

[![CI](https://github.com/victor-kazu/flight-distribution-planning/actions/workflows/ci.yml/badge.svg)](https://github.com/victor-kazu/flight-distribution-planning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A genetic algorithm that builds a daily plan of Brazilian domestic flights and allocates
passengers to them, using connections where needed.

> 🇧🇷 **Resumo em português:** este repositório resolve o projeto final de *PSI3472 – Sistemas
> Eletrônicos Inteligentes II* (Escola Politécnica da USP). Um algoritmo genético monta o plano
> diário de voos entre 14 aeroportos brasileiros com até 400 aeronaves de 200 lugares e aloca
> cerca de 242 mil passageiros por dia a esses voos, com escalas quando preciso. O objetivo é
> atender o máximo de passageiros no menor tempo total de viagem.

## Problem

Given:

- **14 airports** and the flight time between every pair (`TAB_TV`, in multiples of 60 min);
- the **daily origin–destination demand** (`TAB_OD`, ~242,000 passengers);
- a fleet of **up to 400 aircraft** with **200 seats** each;
- departures on the hour, **from 06:00 to 21:00**, and a minimum connection time of **60 min**,

find a set of flights (which aircraft flies which leg, and when) and an assignment of passengers
to those flights that **serves as many passengers as possible while minimising total travel time**.
Direct flights are preferred over connections. The full statement is in
[`docs/assignment.pdf`](docs/assignment.pdf).

## Approach

> 🚧 Work in progress. This section will describe the chromosome encoding, the passenger
> allocation decoder, the fitness function and the genetic operators as they are implemented.

## Project layout

```text
.
├── src/flight_planning/   # library code (typed, installable package)
├── tests/                 # pytest test suite
├── docs/                  # assignment statement and supporting material
└── .github/workflows/     # CI: lint, type-check and tests on Python 3.11–3.13
```

## Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

## Development

```bash
ruff check .            # lint
ruff format .           # format
mypy                    # static type-check
pytest                  # run tests with coverage
```

CI runs the same checks on every push to `main` and on every pull request.

## License

[MIT](LICENSE) © Victor Kazunori Moreira Yoshioka
