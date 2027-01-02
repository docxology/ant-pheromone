# Manuscript rendering

The reproduction manuscript lives in `docs/manuscript/`:

- `config.yaml` — paper metadata with version `2026.12.24`, authors, publication block, and ordered `files`
- `references.bib` — bibliography (Dussutour et al. 2009; Saund & Friedman 2023; source record)
- `00_abstract.md`, `01_experiments.md`, `02_methods.md`, `03_reproduced_curves.md`, `04_limitations.md`, `99_references.md`
- `preamble.md` — LaTeX preamble for the pinned Template PDF build
- `assets/` — checked-in comparison figure, registry, and headless renderer; `figures/` documents the standard figure location

All six listed sections are placeholder-free.

## Standard offline render

The helper scripts require PyYAML, which the locked environment provides (`uv sync --locked --group dev --python 3.12`):

```bash
.venv/bin/python scripts/render_manuscript.py --root . --validate-only
.venv/bin/python scripts/render_manuscript.py --root . --formats md,html --output-dir output/manuscript
.venv/bin/python scripts/render_manuscript.py --root . --check
```

Rendered output belongs under ignored `output/manuscript/` with a deterministic `render_manifest.json` of SHA-256 digests; never hand-edit rendered outputs. Regenerate the figure with `MPLBACKEND=Agg .venv/bin/python docs/manuscript/assets/render_figure.py docs/manuscript/figures/foraging-curves.png`; the `assets/README.md` and `assets/figure_registry.json` record caption and alternative text.

## Pinned Template PDF build

The canonical PDF build with Pandoc and XeLaTeX at Template commit `87704feae0a4490ef7dad9c931d268e8c30273c2` is documented in [../manuscript/README.md](../manuscript/README.md). It uses the checked-in figure and registry and writes validation reports under `output/reports/`; it is separate from the offline standard render.
