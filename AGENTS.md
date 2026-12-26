# AGENTS.md — ant-pheromone

Guidance for agents working in this repository.

## What this repository is

One Python module, `pheromoneModel.py` (about 1,085 lines), that tests a
single-pheromone hypothesis against the two-pheromone account of big-headed ant
recruitment. It is a published-model reproduction, not an application.

- Target paper: Dussutour, Nicolis, Shephard, Beekman & Sumpter (2009), "The role
  of multiple pheromones in food recruitment by ants", *J Exp Biol* 212:2337–2348,
  doi:10.1242/jeb.029827.
- This model's paper: Saund & Friedman (2023), "A Single-Pheromone Model Accounts
  for Empirical Patterns of Ant Colony Foraging Previously Modeled Using Two
  Pheromones", *Cognitive Systems Research* 80:81–89,
  doi:10.1016/j.cogsys.2023.02.005.

The claim under test: ants lay one pheromone whether exploring or exploiting, but
lay more while exploiting, leaving a stronger trail. Pheromone decays
exponentially with time. Two experimental conditions are compared, E+F vs E and
E+F vs N.

## Layout

| Path | Role |
|---|---|
| `pheromoneModel.py` | The whole model, simulation, and figure generation |
| `tests/` | Automated entry-point and regression tests (`tests/test_model.py`) |
| `archives/` | Superseded implementations (`pheromone_simple_1.py`, `pheromones1.py`–`pheromones3.py`). Kept for provenance; not maintained |
| `docs/AGENTS.md` | Directory-scoped guidance (single-file research code, no packaging) |
| `README.md` | Purpose, usage, and links to the maintained documentation |

There is no `src/` split or importable distribution: the module at the
repository root stays directly importable as the published artefact.
`pyproject.toml` is a metadata-only PEP 621 manifest required by the docxology
public-repository standard (version, dependencies, and metadata) and
intentionally declares no build backend. Do not add packaging or build tooling
to "modernise" it. The automated test
suite lives in `tests/`, and CI runs lint and tests on push/PR.

## Running

Follow the [user guide](docs/README.md) for the pinned dependency setup,
entry points, and native curve verification. The
[reproduction manuscript](docs/manuscript/README.md) gives the PDF build.

The module header lists every entry point, including the parameter-optimisation
functions. `gl_parameter_bundle_opt_12` and `gl_parameter_bundle_opt_4` are the
fitted bundles for the two experiments; `gl_parameter_bounds`,
`parameterBundleToArray`, and `parameterBundleArrayToDict` are the optimisation
plumbing.

## Conventions

- Module-level `gl_*` names are deliberate: they are the model's global
  parameter and lookup-table state, and the entry points mutate them. Preserve
  that style rather than threading state through arguments; changing it would
  break the reproduction.
- `archives/` is append-only history. Do not edit or delete files there.
- Numerical changes alter published results. If you change a constant or a
  solver, say which figure or table it moves, and regenerate that output.

## Verification

Run the automated tests with `MPLBACKEND=Agg .venv/bin/python -m pytest tests -q`
(covering the lookup table, analytical model, dynamic simulation, score
functions, and the headless figure renderer). Numerical changes still alter
published results: if you change a constant or a solver, say which figure or
table it moves, and regenerate that output and compare it with the published
figures. Report which entry point you ran and which figure you inspected.
