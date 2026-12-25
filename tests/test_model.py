"""Automated tests for the single-pheromone model entry points."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pheromoneModel as ph  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_parameter_bundles_and_bounds_are_consistent() -> None:
    for bundle in (
        ph.gl_parameter_bundle_opt_12,
        ph.gl_parameter_bundle_opt_4,
        ph.gl_parameter_bundle_opt_124,
    ):
        arr = ph.parameterBundleToArray(bundle)
        assert len(arr) == 12
        back = ph.parameterBundleArrayToDict(arr)
        assert set(back) == set(bundle)
        for key, value in bundle.items():
            assert back[key] == pytest.approx(value)
    assert len(ph.gl_param_lower_bounds) == len(ph.gl_param_upper_bounds) == 12
    assert all(lo <= hi for lo, hi in zip(ph.gl_param_lower_bounds, ph.gl_param_upper_bounds))


def test_decay_rate_and_amplification_helpers() -> None:
    rate = ph.figureDecayRate(c1=10, t=90, noise_level=0.02)
    assert rate == pytest.approx(math.log(0.02 / 10) / 90)
    assert ph.amplifySignal(10) > ph.amplifySignal(1) > 0
    with pytest.raises((TypeError, ValueError)):
        ph.amplifySignal(0)


def test_ratio_map_is_bounded_and_symmetric() -> None:
    for a, b in ((5, 1), (1, 5), (2, 2), (0, 3)):
        r = ph.mapGetRatio(a, b)
        assert 0.0 <= r <= 1.0
    assert ph.mapGetRatio(5, 1) > 0.5
    assert ph.mapGetRatio(1, 5) < 0.5
    assert ph.mapGetRatio(2, 2) == pytest.approx(0.5)
    assert ph.fracFromDistToMid(0) == pytest.approx(0.0, abs=1e-9)
    assert 0.0 <= ph.fracFromDistToMid(1) <= 1.0
    assert ph.distToMid(3, 1) == pytest.approx(math.sqrt(2))


def test_lookup_table_setup_and_nearest_lookup(capsys: pytest.CaptureFixture[str]) -> None:
    lut = ph.setupTable(c1=10, c2=1)
    capsys.readouterr()
    assert len(lut) == 48
    ph1, ph2, frac = lut[0]
    assert ph.lookupFraction(ph1, ph2, lut) == pytest.approx(frac)
    ph.setTable(c1=10)
    capsys.readouterr()
    assert len(ph.getLUT()) == 48


def test_lookup_and_analytical_plot_entry_points(capsys: pytest.CaptureFixture[str]) -> None:
    ph.runExp12_LookupModel(c1=10, c2=1)
    capsys.readouterr()
    assert len(plt.get_fignums()) == 1
    plt.close("all")
    ph.runExp12_AnalyticalModel(ph.gl_parameter_bundle_opt_12)
    assert len(plt.get_fignums()) == 1


def test_dynamic_and_travel_simulations_return_valid_trajectories(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ratio = ph.simulateDynamic(ph.gl_parameter_bundle_opt_4, plot_p=False)
    capsys.readouterr()
    assert len(ratio) == 3 * ph.gl_trial_duration
    assert all(0.0 <= r <= 1.0 for r in ratio)
    assert ratio[0] == pytest.approx(0.5)  # symmetric start before pheromone accumulates
    assert ratio[1] > 0.5  # food starts on branch A
    ratio_ar: list[float] = []
    ph1, ph2 = ph.simulateYJunctionTravel(0, 0, True, False, ratio_ar, ph.gl_parameter_bundle_opt_4)
    capsys.readouterr()
    assert len(ratio_ar) == ph.gl_trial_duration
    assert ph1 >= ph.gl_noise_level and ph2 >= ph.gl_noise_level


def test_score_functions_are_finite(capsys: pytest.CaptureFixture[str]) -> None:
    score12 = ph.exp12ScoreFunction(ph.gl_parameter_bundle_opt_12)
    capsys.readouterr()
    assert math.isfinite(score12) and score12 >= 0
    score4 = ph.exp4ScoreFunction(ph.gl_parameter_bundle_opt_4)
    capsys.readouterr()
    assert math.isfinite(score4) and score4 >= 0


def test_headless_figure_renderer_script(tmp_path: Path) -> None:
    out = tmp_path / "curves.png"
    result = subprocess.run(
        [sys.executable, str(ROOT / "docs" / "manuscript" / "assets" / "render_figure.py"), str(out)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    assert result.returncode == 0, result.stderr
    assert out.is_file() and out.stat().st_size > 5000
