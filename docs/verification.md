# Verification — ant-pheromone

Run verification from a clean checkout with Python 3.12 and [uv](https://docs.astral.sh/uv/). The model is the single root module `pheromoneModel.py`; the pinned numerical environment is `docs/requirements.txt`.

## Environment and tests

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python docs/requirements.txt
MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```

The automated suite in `tests/test_model.py` covers parameter bundles and bounds, decay and amplification helpers, the ratio map, lookup-table setup and nearest lookup, analytical and lookup plot entry points, dynamic and travel simulations, score functions, and the headless figure renderer.

## Run the model and regenerate the figure

```bash
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_LookupModel()'
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_AnalyticalModel(ph.gl_parameter_bundle_opt_12)'
.venv/bin/python -c 'import pheromoneModel as ph; ph.simulateDynamic(ph.gl_parameter_bundle_opt_4)'
MPLBACKEND=Agg .venv/bin/python docs/manuscript/assets/render_figure.py /tmp/ant-foraging-curves.png
```

Inspect the rendered figure for both decay comparisons, food-switch timing, and plotted fraction range. Compare any changed numerical output against the published figure and report which entry point and figure moved; numerical changes alter published results.

## Repository-standard checks

The helper scripts need PyYAML in the Python environment (for example `uv pip install --python .venv/bin/python pyyaml` or a Python environment with PyYAML):

```bash
.venv/bin/python scripts/check_versioning.py
.venv/bin/python scripts/render_manuscript.py --root . --validate-only
.venv/bin/python scripts/render_manuscript.py --root . --formats md,html --output-dir output/manuscript
.venv/bin/python scripts/render_manuscript.py --root . --check
```

`check_versioning.py` verifies CalVer `2026.12.24` agrees across `pyproject.toml`, `CITATION.cff`, and the newest released `CHANGELOG.md` heading. `render_manuscript.py` verifies the six listed manuscript sections exist, are non-empty, stay inside `docs/manuscript/`, and contain no unresolved placeholders, and that `output/manuscript/` matches `render_manifest.json` SHA-256 digests.

Run the docxology compliance audit from a checkout of `docxology/template_docxology_public`:

```bash
python scripts/check_compliance.py --root /path/to/ant-pheromone
```

The metadata-only `pyproject.toml` has no `src/<package>/__init__.py` because the repository is a single root module; the checker reports `versioning.package` as a recommended warning, documented in `compliance_profile.yaml`.

## Pinned Template PDF build

The canonical PDF build uses the pinned Template renderer at commit `87704feae0a4490ef7dad9c931d268e8c30273c2` with Pandoc, XeLaTeX, and the checked-in figure registry; exact commands are in [manuscript/README.md](manuscript/README.md).

## What each surface proves

| Surface | Verified by | Proves |
| --- | --- | --- |
| Automated tests | `MPLBACKEND=Agg .venv/bin/python -m pytest tests -q` | Entry points, helpers, simulations, and figure renderer behave as recorded |
| Figure verification | `docs/manuscript/assets/render_figure.py` | Headless reproduction of the decay and food-switch curves beside transcribed observations |
| Versioning | `scripts/check_versioning.py` | `2026.12.24` agrees in `pyproject.toml`, `CITATION.cff`, and `CHANGELOG.md` |
| Standard manuscript | `scripts/render_manuscript.py` validate/render/`--check` | Six listed placeholder-free sections and manifest digests are valid |
| Pinned PDF build | Template stage 03/04 commands in [manuscript/README.md](manuscript/README.md) | Combined PDF and validation reports; separate from the offline standard render |
