# Contributing to ant-pheromone

ant-pheromone is a single-module Python reproduction companion for the single-pheromone model of big-headed ant foraging. Keep it directly importable as `pheromoneModel.py`; there is no `src/` package or build backend.

## Workflow

1. Read [AGENTS.md](AGENTS.md), [docs/repository-standard.md](docs/repository-standard.md), and the [user guide](docs/README.md).
2. Create a focused branch from `main` and use the locked Python 3.12 environment from [uv.lock](uv.lock) (`uv sync --locked --group dev --python 3.12`); [docs/requirements.txt](docs/requirements.txt) mirrors the same pins.
3. Keep code, docs, manuscript, figure outputs, tests, and [CHANGELOG.md](CHANGELOG.md) in sync. Preserve the module-level `gl_*` state style and treat `archives/` as append-only history.
4. Run the checks in [docs/verification.md](docs/verification.md): automated tests, figure render, version consistency, and manuscript validation. Numerical changes alter published results: state which figure or table moved and regenerate that output.
5. Open a pull request with problem, change, and validation evidence. Required CI checks must pass; never commit secrets, force-push, move tags, or bypass failing gates.

Do not hand-edit the generated figure or rendered manuscripts; regenerate them from their producers.
