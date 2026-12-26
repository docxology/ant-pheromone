# Testing

Tests live under `tests/test_model.py` and exercise the real model module and figure generator with the pinned environment from `docs/requirements.txt`.

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python docs/requirements.txt
MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```

The suite covers parameter bundle conversion and bounds, decay and amplification helpers, the ratio map, lookup-table setup and nearest lookup, lookup/analytical plotting, dynamic and travel simulations, score functions, and the headless figure renderer. Keep tests deterministic and offline; do not mock the model behavior under test.

`.github/workflows/ci.yml` installs pinned runtime dependencies plus pytest, Ruff, and PyYAML, runs Ruff on `pheromoneModel.py`, `tests`, and `docs/manuscript/assets/render_figure.py`, runs the test suite, and validates version consistency and manuscript sources/outputs with `scripts/check_versioning.py` and `scripts/render_manuscript.py`.
