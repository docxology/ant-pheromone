# Ant foraging model documentation

## Repository-standard documentation

- [Documentation index](documentation-index.md) — complete map of documentation pages and guides.
- [Repository standard](repository-standard.md) — the docxology public-repository standard this repository follows.
- [Verification](verification.md) — exact model, test, figure, and standard verification commands.
- [Getting started](guides/getting-started.md), [testing](guides/testing.md), [manuscript rendering](guides/manuscript-rendering.md), and [versioning and releases](guides/versioning-and-releases.md) — task-oriented guides.
- [API index](api/index.md) and [model API](api/README.md) — function and helper reference.
- [Release notes v2026.12.24](releases/v2026.12.24.md) — release record and standard adoption.

- [Setup](#setup)
- [Run the model](#run-the-model)
- [Model API](api/README.md)
- [Verify the curves](#verify-the-curves)
- [Reproduction manuscript](manuscript/README.md)

## Setup

The reproduction uses [a single Python module](../pheromoneModel.py). Install
[uv](https://docs.astral.sh/uv/) and prepare the pinned Python 3.12 dependency
environment from the repository root.

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python docs/requirements.txt
```

The older implementations under [archives](../archives/) remain a historical
record. The run instructions use the module at the repository root.

## Run the model

```bash
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_LookupModel()'
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_AnalyticalModel(ph.gl_parameter_bundle_opt_12)'
.venv/bin/python -c 'import pheromoneModel as ph; ph.simulateDynamic(ph.gl_parameter_bundle_opt_4)'
```

Each invocation displays a Matplotlib plot when a graphical backend is
available. The lookup plot uses nearest neighbors from the transcribed
preference tables. It replays the observations through the assumed decay
model. Use it as a recoding check. The analytical plot uses the fitted bundle for the
trail-decay comparisons. The dynamic model uses the fitted bundle for
the food-switch experiment, and `simulateDynamic(..., plot_p=False)`
returns its branch-A trajectory for analysis.

Use the default inputs for the lookup reproduction, or supply starting
concentrations to rebuild the lookup table and decay rate for that call.
The analytical function accepts a parameter bundle and computes its own decay
rate. The three
`findOptimalParameters_*` functions rerun the original optimizations.
The routine reproduction uses the stored fitted bundles.

## Verify the curves

Generate a headless figure showing the fitted analytical and dynamic
curves beside the transcribed observations. The figure script writes
the PNG to the path you supply.

```bash
.venv/bin/python docs/manuscript/assets/render_figure.py /tmp/ant-foraging-curves.png
```

Check both decay comparisons, the food-switch timing, and the plotted
fraction range. The [manuscript](manuscript/README.md) explains the origin
and limitations of the embedded observations. The project's automated tests
live in `tests/test_model.py` and run with
`MPLBACKEND=Agg .venv/bin/python -m pytest tests -q`; the native verification
above still exercises the original plot functions for visual curve checks.
