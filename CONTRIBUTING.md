# Contributing

Contributions are welcome. This guide covers the setup, the commands you will use, the conventions the code follows
and the checks every change has to pass. `SPEC.md` is the contract for what the benchmark does; read it before
changing behavior.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv python install 3.12
uv sync --all-extras    # runtime, the provider SDKs (live mode and adapter tests) and dev tools
```

Live runs also need a `.env` copied from `.env.example`. Never commit `.env`.

## Commands

| Command | What it does |
|---|---|
| `make lint` | `ruff check` and `ruff format --check` |
| `make format` | apply ruff formatting and safe fixes |
| `make test` | the offline test suite; tests marked `network` are skipped |
| `make demo` | verify the data, run every adapter offline, print the leaderboard (no keys) |
| `make results` | regenerate `results/` and the leaderboard block in `README.md` from a fresh offline run |
| `make data-verify` | check `data/` against `data/MANIFEST.json` |
| `make data-synth` | regenerate the synthetic sets and check they are unchanged |
| `make data-fetch` | rebuild the real samples from the pinned upstream files (needs internet) |
| `make live MODELS=a,b` | a live run against real providers; needs `.env` and costs money |
| `make ci` | lint, tests and the demo, the same steps as `.github/workflows/ci.yml` |

## How a change is made

1. Describe the new or changed behavior in `SPEC.md`.
2. Add or update the acceptance test for it in `tests/acceptance/` (each requirement has its own test module).
3. Write the code until the test passes, with unit tests for anything fiddly.

## Conventions

- Python 3.12, ruff for lint and formatting (line length 100), type hints on public functions.
- Library code returns values and raises errors; only `cli.py` prints.
- Provider SDKs are optional extras. Import them inside the function that builds a live client, so offline mode and
  the tests of other parts run without them.
- Every external call goes through an adapter in `providers/`. A new adapter comes with an offline client in
  `providers/offline.py` and a contract test against its real SDK, through a loopback HTTP stub or botocore's
  Stubber.
- Data files are generated, never edited by hand. Run `plbench data synth --write` or
  `plbench data fetch --write`, which also refresh `data/MANIFEST.json`. A new dataset needs its license checked
  and recorded in `DATA.md`.
- Offline results are always labeled `(offline)`. An offline number is never presented as a model's result.
- Prices live in `configs/pricing.yaml` with a source URL and the date they were checked. An unknown price stays
  `null`, so the leaderboard shows `n/a` rather than a guess.
- Tests stay offline. Loopback stubs are fine.
- Comments explain why the code does something, not what it does.

## The test gate

Every change passes all three:

```bash
make lint && make test && make demo
```

If a change moves any score in the offline run, run `make results` and commit the updated `results/` and `README.md`
together with the change.
