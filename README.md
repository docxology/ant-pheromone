# ant-pheromone

Python reproduction companion for the single-pheromone model of big-headed
ant foraging described by Saund and Friedman. The model compares predicted
branch preferences with observations transcribed from Dussutour et al.

- [User guide](docs/README.md) covers setup, model entry points, and verification.
- [Reproduction manuscript](docs/manuscript/README.md) covers methods, evidence,
  and the pinned PDF build.

## Usage

**Prerequisites:** Python 3.12 and [uv](https://docs.astral.sh/uv/). The
reproduction uses the single root module `pheromoneModel.py`.

```bash
# Create the pinned environment from docs/requirements.txt
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python docs/requirements.txt

# Run the main entry points (set MPLBACKEND=Agg for headless use)
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_LookupModel()'
.venv/bin/python -c 'import pheromoneModel as ph; ph.runExp12_AnalyticalModel(ph.gl_parameter_bundle_opt_12)'
.venv/bin/python -c 'import pheromoneModel as ph; ph.simulateDynamic(ph.gl_parameter_bundle_opt_4)'

# Render the headless verification figure
MPLBACKEND=Agg .venv/bin/python docs/manuscript/assets/render_figure.py /tmp/ant-foraging-curves.png

# Run the automated test suite
MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```

See the [user guide](docs/README.md) for parameter-bundle details,
optimisation entry points, and curve verification. Code is MIT licensed and
`docs/` prose is CC BY 4.0 (see [LICENSE](LICENSE)).

[Saund and Friedman (2023)](https://doi.org/10.1016/j.cogsys.2023.02.005) ·
[Dussutour et al. (2009)](https://doi.org/10.1242/jeb.029827)

## Citation

Cite the software using [CITATION.cff](CITATION.cff) and the companion reproduction manuscript. The modeled study is Saund and Friedman (2023), *Cognitive Systems Research* 80:81–89, DOI [10.1016/j.cogsys.2023.02.005](https://doi.org/10.1016/j.cogsys.2023.02.005). The experimental target is Dussutour et al. (2009), *Journal of Experimental Biology* 212:2337–2348, DOI [10.1242/jeb.029827](https://doi.org/10.1242/jeb.029827). The BibTeX bibliography is `docs/manuscript/references.bib`.
