# API index — ant-pheromone

Hand-maintained index of the single root module [`pheromoneModel.py`](../../pheromoneModel.py) at version `2026.12.24`. Interface details and input/output contracts are in [README.md](README.md); the model paper is Saund and Friedman (2023), DOI `10.1016/j.cogsys.2023.02.005`. There is no installed CLI or service endpoint.

## Model entry points

| Function | Signature | Behavior |
| --- | --- | --- |
| `runExp12_LookupModel` | `runExp12_LookupModel(c1=10, c2=1)` | Displays pheromone and preference curves for 120 one-minute samples and returns `None`; rebuilds lookup table and decay rate from `c1`, `c2`, with concentrations at or below the noise floor clamped to the floor |
| `runExp12_AnalyticalModel` | `runExp12_AnalyticalModel(parameter_bundle=gl_initial_parameter_bundle)` | Computes decay from the bundle and displays two panels over 120 minutes; starting concentrations below the bundle's noise floor are clamped |
| `simulateDynamic` | `simulateDynamic(parameter_bundle=gl_parameter_bundle_opt_4, plot_p=True)` | Three successive 45-minute phases with food on A, B, then A; returns 135 branch-A preference fractions with defaults |
| `simulateYJunctionTravel` | `simulateYJunctionTravel(c1=0, c2=0, f1=False, f2=False, ratio_ar=None, ...)` | Y-junction travel simulation used by the dynamic model |
| `simulateOnOff`, `simulateBothOn` | `simulateOnOff(parameter_bundle=gl_parameter_bundle_opt_4)`, `simulateBothOn(parameter_bundle=gl_parameter_bundle_opt_4, n_both_on_segments=4)` | Additional food-switch simulation schedules |

## Optimization and scoring

| Function | Signature | Behavior |
| --- | --- | --- |
| `exp12ScoreFunction` | `exp12ScoreFunction(parameter_bundle)` | Squared-error objective for the trail-decay comparisons |
| `exp4ScoreFunction` | `exp4ScoreFunction(parameter_bundle)` | Squared-error objective for the food-switch experiment |
| `exp12_exp4ScoreFunction` | `exp12_exp4ScoreFunction(parameter_bundle)` | Combined objective: decay squared error plus 0.35 times food-switch squared error |
| `findOptimalParameters_Exp12_AnalyticalModel` | `findOptimalParameters_Exp12_AnalyticalModel(initial_parameter_bundle=gl_initial_parameter_bundle)` | Bounded SciPy L-BFGS-B optimization of the decay objective |
| `findOptimalParameters_Exp4` | `findOptimalParameters_Exp4(initial_parameter_bundle=gl_initial_parameter_bundle, eps=1.0e-08)` | Bounded optimization of the food-switch objective |
| `findOptimalParameters_Exp12_Exp4` | `findOptimalParameters_Exp12_Exp4(initial_parameter_bundle=gl_initial_parameter_bundle, eps=1.0e-08)` | Bounded optimization of the combined objective |

Stored fitted bundles: `gl_parameter_bundle_opt_12` (decay), `gl_parameter_bundle_opt_4` (food switch), and `gl_parameter_bundle_opt_124` (joint fit). `gl_parameter_index_dict`, `parameterBundleToArray`, `parameterBundleArrayToDict`, `printParameterBundle`, `averageParameterBundles`, `gl_param_lower_bounds`, and `gl_param_upper_bounds` define bundle serialization and bounds.

## Lookup and choice helpers

| Function | Signature | Behavior |
| --- | --- | --- |
| `setupTable` | `setupTable(c1=10, c2=1)` | Rebuilds the lookup table from transcribed observations with floor clamping; returns the table |
| `setTable` | `setTable(c1=10)` | Rebuilds the global lookup table and updates the global decay rate |
| `getLUT` | `getLUT()` | Returns the current global lookup table |
| `lookupFraction` | `lookupFraction(ph1, ph2, lut, print_p=False)` | Nearest-neighbor lookup over the table without interpolation |
| `figureDecayRate` | `figureDecayRate(c1=10, t=90, noise_level=.02)` | Exponential decay rate from starting concentration, time, and noise floor |
| `amplifySignal` | `amplifySignal(x, amp_A=gl_amp_A, amp_B=gl_amp_B, amp_C=gl_amp_C)` | Signal amplification rule |
| `distToMid`, `fracFromDistToMid` | `distToMid(xpr, ypr)`, `fracFromDistToMid(dist, s_m=gl_s_m, d_0_m=gl_d_0_m)` | Distance-to-equal-signal and branch-choice mapping |
| `mapGetRatio` | `mapGetRatio(fbr1, fbr2, s_m=gl_s_m, d_0_m=gl_d_0_m, s_0=gl_s_0, s_r=gl_s_r, d_0_r=gl_d_0_r)` | Bounded symmetric ratio map |
| `plotFracTable`, `plotLUT` | `plotFracTable(frac_table=None)`, `plotLUT(max_range=10)` | Matplotlib display helpers for transcribed fractions and lookup state |

Module-level `gl_*` globals hold parameter and lookup state and are intentionally mutated by entry points, matching the published reproduction. The headless figure generator is [`docs/manuscript/assets/render_figure.py`](../manuscript/assets/render_figure.py); its output registry is `docs/manuscript/assets/figure_registry.json`.
