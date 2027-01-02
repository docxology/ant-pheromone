"""Check the figure path consumed by Template and source readers."""

import json
from pathlib import Path


def test_reproduced_curves_link_matches_registry() -> None:
    manuscript = Path(__file__).resolve().parents[1] / "docs" / "manuscript"
    registry = manuscript / "assets" / "figure_registry.json"
    (figure,) = json.loads(registry.read_text(encoding="utf-8"))["figures"]
    section = (manuscript / "03_reproduced_curves.md").read_text(encoding="utf-8")
    target = f"figures/{figure['filename']}"
    assert (manuscript / target).is_file()
    assert f"![{figure['caption']}]({target}){{#{figure['label']} " in section
