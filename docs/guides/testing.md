# Testing

Tests live under `tests/test_model.py` and exercise the real model module and figure generator with the locked Python 3.12 environment from `uv.lock` (`uv sync --locked --group dev --python 3.12`), whose pins are also listed in `docs/requirements.txt`.

```bash
uv sync --locked --group dev --python 3.12
MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```

The suite covers parameter bundle conversion and bounds, decay and amplification helpers, the ratio map, lookup-table setup and nearest lookup, lookup/analytical plotting, dynamic and travel simulations, score functions, and the headless figure renderer. Keep tests deterministic and offline; do not mock the model behavior under test.

`.github/workflows/ci.yml` installs the same locked environment with `uv sync --locked --group dev`, runs Ruff on `pheromoneModel.py`, `tests`, and `docs/manuscript/assets/render_figure.py`, runs the test suite, and validates version consistency and manuscript sources/outputs with `scripts/check_versioning.py` and `scripts/render_manuscript.py`.
