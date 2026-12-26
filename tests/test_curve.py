"""The data-needed curve: tier-1 error of probes refitted on fewer training scenes per task."""

import json
import subprocess
import sys

import pytest

from time_probe.analysis.curve import data_curve
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

SIZES = (3, 10, 40, 160)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("curve")
    # Wide features, so a probe fitted on a few scenes overfits.
    write_synthetic_dataset(root, SyntheticSpec(signal=1.0, width=64, seed=5))
    return root


@pytest.fixture(scope="module")
def curve(root):
    return data_curve(root, sizes=SIZES, n_draws=4, n_boot=200)


def _available(root):
    """Successful fit-split scenes per task, from the metadata."""
    metas = [json.loads(p.read_text()) for p in root.glob("*.json")]
    out = {}
    for m in metas:
        if m["scene_id"] < 128 and m["success"] and m["noise_seed"] == 0:
            out.setdefault(m["task_id"], set()).add(m["scene_id"])
    return {k: len(v) for k, v in sorted(out.items())}


def test_curve_fits_on_exactly_the_requested_scenes_per_task(root, curve):
    assert [p["requested_scenes_per_task"] for p in curve["points"]] == list(SIZES)
    for p in curve["points"][:3]:
        n = p["requested_scenes_per_task"]
        assert p["capped"] is False
        assert p["scenes_per_task"] == {str(k): n for k in (0, 1, 2)}
        assert p["n_fit_rollouts"] == 3 * n


def test_a_size_above_the_available_scenes_is_capped_and_reported(root, curve):
    available = _available(root)
    assert max(available.values()) < 160
    last = curve["points"][-1]
    assert last["capped"] is True
    assert last["scenes_per_task"] == {str(k): v for k, v in available.items()}
    assert last["n_fit_rollouts"] == sum(available.values())
    assert curve["available_scenes_per_task"] == {str(k): v for k, v in available.items()}


def test_command_writes_curve_table_and_figure(root, tmp_path):
    out = tmp_path / "curve"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "curve", str(root), "--out", str(out), "--sizes", "3", "160",
         "--n-draws", "2", "--n-boot", "50", "--cache", str(tmp_path / "cache"), "--workers", "1"],
        check=True, capture_output=True,
    )
    written = json.loads((out / "curve.json").read_text())
    assert written["sizes"] == [3, 160]
    assert (out / "curve.png").stat().st_size > 0
    md = (out / "curve.md").read_text()
    assert "160 (capped)" in md and "never resampled" in md


def test_error_falls_as_training_size_rises_on_planted_data(curve):
    mae = [p["evaluation"]["metrics"]["point_probe"]["mae_t0"]["value"] for p in curve["points"]]
    assert mae[0] > mae[1] > mae[2] >= mae[3] - 0.1
    assert mae[2] < 0.9 * mae[0]
    lo, hi = curve["points"][0]["evaluation"]["metrics"]["point_probe"]["mae_t0"]["ci"]
    assert lo <= mae[0] <= hi
