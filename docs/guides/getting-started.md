# Getting started

ant-pheromone is a Python reproduction companion for the single-pheromone model of big-headed ant foraging described by Saund and Friedman (2023), comparing its predictions with observations transcribed from Dussutour et al. (2009). The code is one root module, [`pheromoneModel.py`](../../pheromoneModel.py).

## Prerequisites and setup

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Pinned numerical dependencies in [../requirements.txt](../requirements.txt) (`matplotlib`, `numpy`, `scipy`)

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python docs/requirements.txt
```

## Run the model

```bash
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_LookupModel()'
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_AnalyticalModel(ph.gl_parameter_bundle_opt_12)'
.venv/bin/python -c 'import pheromoneModel as ph; ph.simulateDynamic(ph.gl_parameter_bundle_opt_4)'
```

Set `MPLBACKEND=Agg` for headless use. See the [user guide](../README.md) for parameter bundles, optimization entry points, and curve verification, and [../api/README.md](../api/README.md) for the API. Run the tests with `MPLBACKEND=Agg .venv/bin/python -m pytest tests -q`, see [../verification.md](../verification.md), and follow the [repository standard](../repository-standard.md).
