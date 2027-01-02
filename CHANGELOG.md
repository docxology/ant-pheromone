# Changelog

## [Unreleased]

- Move the unchanged comparison figure to `docs/manuscript/figures/` so the pinned Template renderer can match it to its registry entry.
- Adopt the docxology public-repository standard documentation, citation, metadata-only project manifest, manuscript validation, and CI checks; no model behavior, recorded result, or figure changes.
- Document the locked `uv sync --locked --group dev --python 3.12` environment for setup and tests, and align `docs/requirements.txt` with `uv.lock` (including pytest, PyYAML, Ruff, and the `pyparsing` pin).
- Make the offline manuscript render run citeproc with the bibliography and manuscript resource path, embed the figure in standalone HTML, and fail on Pandoc warnings instead of silently dropping citations, references, or the figure.
- Update the manuscript `ant-source` citation to revision `15ccb90`, the 2026.12.24 commit whose parameter bundles reproduce the checked-in figure.
- Fix the `run.sh` Python 3 fallback and make it exit nonzero when PyYAML or pytest is missing.

## [2026.12.24] - 2026-12-24

- Restored the recorded optimizer precision in the stored parameter bundles
  (`gl_parameter_bundle_opt_12`, `gl_parameter_bundle_opt_4`,
  `gl_parameter_bundle_opt_124`) so each bundle reproduces its documented
  objective value. Regenerated `docs/manuscript/assets/foraging-curves.png`.
- Clamped starting concentrations at or below the noise floor in `setupTable`,
  `runExp12_LookupModel`, and `runExp12_AnalyticalModel`, matching the
  convention already used by `exp12ScoreFunction` and the dynamic simulation.
  Optimizer results can now be passed directly to the analytical display.
- Moved the completed `AP-01`–`AP-03` items out of `TODO.md`.

## 2026-12-23 — PR #14

- `runExp12_LookupModel` now rebuilds its lookup table and decay rate from the
  supplied concentrations.
- Lookup-model branch concentrations no longer carry an extra noise-level
  offset.
- `printParameterBundle` prints correct labels and accepts `dict`, `list`, and
  `ndarray` bundles.
