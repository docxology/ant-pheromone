# Model API

The complete function and helper index is in [index.md](index.md).

The maintained interface is the directly imported
[`pheromoneModel.py`](../../pheromoneModel.py). Use the
[setup and run guide](../README.md#setup) to prepare the numerical environment.
This repository supplies neither an installed CLI nor a service endpoint.
The files under [archives](../../archives/) preserve earlier implementations.

| Entry point | Inputs, output, and effects |
| --- | --- |
| `runExp12_LookupModel(c1=10, c2=1)` | Displays pheromone and preference curves for 120 one-minute samples and returns `None`. It rebuilds the lookup table and decay rate from `c1` and `c2`; the table contains the two transcribed preference series sampled every five minutes from minute 5 through 120. Starting concentrations at or below the noise floor are clamped to the floor, matching the scoring function. The routine picks the nearest available concentration pair, without interpolation, including beyond the observed time range. |
| `runExp12_AnalyticalModel(parameter_bundle=gl_initial_parameter_bundle)` | Computes decay from the supplied bundle and displays two panels over 120 one-minute samples. It returns `None`. Starting concentrations at or below the bundle's noise floor are clamped to the floor, matching the scoring function, so any parameter bundle returned by the optimizer can be passed directly. Use `gl_parameter_bundle_opt_12` to reproduce the fitted decay curves. The [companion figure script](../manuscript/assets/render_figure.py) extracts the resulting Matplotlib line data. |
| `simulateDynamic(parameter_bundle=gl_parameter_bundle_opt_4, plot_p=True)` | Runs three successive 45-minute phases with food on A, B, then A. Returns a list of 135 branch-A preference fractions with defaults. Pass `plot_p=False` to skip the display. The simulation writes diagnostic text to stdout. |
| `findOptimalParameters_Exp12_AnalyticalModel`, `findOptimalParameters_Exp4`, `findOptimalParameters_Exp12_Exp4` | Given a starting parameter bundle, minimize the decay, dynamic or combined squared-error objective with SciPy's bounded L-BFGS-B. Return an optimization result. The last two expose `eps`; the source owns their solver settings and bounds. |

The stored fitted bundles `gl_parameter_bundle_opt_12`,
`gl_parameter_bundle_opt_4` and `gl_parameter_bundle_opt_124` correspond to
the decay, food-switch and joint fits. The combined objective adds the
decay squared error to 0.35 times the food-switch squared error. The
[`gl_parameter_index_dict` declaration in the model](../../pheromoneModel.py)
and conversion helpers define the order for list inputs.

`setupTable`, `setTable`, `getLUT`, and `lookupFraction` expose the lookup
state used by the reproduction. Import creates the default table and prints
its rows. `setTable(c1)` rebuilds the global table and updates the global
decay rate. `setupTable(c1, c2)` clamps starting concentrations at or below
the noise floor to the floor, matching `exp12ScoreFunction`. The lookup reuses
transcribed observations as input, so its curves show what the recoding
reproduces. The [methods](../manuscript/02_methods.md) explain the evidence and
interpretation boundaries for the fitted comparisons.
