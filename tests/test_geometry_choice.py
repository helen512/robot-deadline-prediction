"""The geometry baseline's design (fit at t = 0, or on all steps) is chosen on the validation split."""

import numpy as np
import pytest

from time_probe.analysis.geometry import load_with_geometry
from time_probe.analysis.selection import choose_geometry_baseline
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("geometry_choice")
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1), scenes=range(200), seed=8))
    return load_with_geometry(root, ())


def test_both_designs_are_scored_on_the_successful_validation_rollouts(ds):
    choice = choose_geometry_baseline(ds, n_boot=50)
    r = ds.rollouts
    n_val = int(((r["split"] == "val") & r["success"]).sum())
    ev = choice["evaluation"]
    assert ev["n_rollouts"] == n_val
    assert {"geometry_t0", "geometry_all_steps"} <= set(ev["metrics"])
    # The difference is all-steps minus t = 0, with a paired interval.
    assert "geometry_all_steps" in ev["difference"]


def test_the_design_with_the_lower_validation_error_over_all_steps_is_chosen(ds):
    choice = choose_geometry_baseline(ds, n_boot=50)
    mae = {d: choice["evaluation"]["metrics"][f"geometry_{d}"]["mae_all_steps"]["value"] for d in ("t0", "all_steps")}
    assert choice["chosen"] == min(mae, key=mae.get)
    assert np.isfinite(list(mae.values())).all()
