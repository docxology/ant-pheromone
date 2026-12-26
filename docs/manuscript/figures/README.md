# Manuscript figures

The checked-in comparison figure, its caption/alternative-text registry, and the headless figure generator live under [`../assets/`](../assets/README.md) (`foraging-curves.png`, `figure_registry.json`, and `render_figure.py`). This directory records the standard figure location expected by the docxology manuscript layout and points to those real assets. Regenerate the figure with `MPLBACKEND=Agg .venv/bin/python docs/manuscript/assets/render_figure.py docs/manuscript/assets/foraging-curves.png`; rendered copies belong under `output/` and must not be hand-edited.
