"""Tier 2 and tier 3 transfer tables, end to end from synthetic rollout datasets on disk."""

import json
import subprocess
import sys

import numpy as np
import pytest

from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.analysis.transfer import transfer_tables

SEED = 4


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Seen tasks 0-2 and unseen tasks 7-8 of libero_object, plus 20 stock scenes of two tasks in
    libero_spatial and in libero_10 (whose second object of interest is a fixture)."""
    root = tmp_path_factory.mktemp("transfer")
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1, 2, 7, 8), signal=1.0, seed=SEED))
    write_synthetic_dataset(root, SyntheticSpec(suite="libero_spatial", perturb=False, tasks=(0, 1), scenes=range(20),
                                                fail_rate=0.0, seed=SEED))
    write_synthetic_dataset(root, SyntheticSpec(suite="libero_10", perturb=False, tasks=(0, 1), scenes=range(20),
                                                fail_rate=0.0, fixture_basket=True, task_base={0: 240.0, 1: 260.0},
                                                seed=SEED))
    return root


@pytest.fixture(scope="module")
def tables(root):
    return transfer_tables(root, n_boot=200)


def _metas(root):
    return [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]


def test_tier2_task_mean_is_the_mean_over_all_training_rollouts(root, tables):
    metas = _metas(root)
    fit = [m["task_time_steps"] for m in metas
           if m["suite"] == "libero_object" and m["task_id"] in (0, 1, 2) and m["scene_id"] < 128 and m["success"]]
    tier2 = np.array([m["task_time_steps"] for m in metas if m["task_id"] in (7, 8) and m["success"]], float)
    expected = np.mean(np.abs(tier2 - np.mean(fit)))
    got = tables["tier2"]["groups"]["all"]["evaluation"]["metrics"]["task_mean"]["mae_t0"]["value"]
    assert got == pytest.approx(expected)


def test_tier3_suites_keep_their_scenes_apart(tables):
    groups = tables["tier3"]["groups"]
    # Task ids and stock scene numbers repeat across suites; the 2 x 2 x 20 scenes stay distinct.
    assert groups["all"]["evaluation"]["n_scenes"] == 80
    assert groups["libero_spatial"]["evaluation"]["n_scenes"] == 40
    assert set(groups) == {"all", "libero_spatial", "libero_10"}


def test_tier3_task_mean_does_not_borrow_a_training_task_with_the_same_id(root, tables):
    # libero_spatial task 0 is not libero_object task 0: it gets the mean over all training rollouts.
    metas = _metas(root)
    fit = [m["task_time_steps"] for m in metas
           if m["suite"] == "libero_object" and m["task_id"] in (0, 1, 2) and m["scene_id"] < 128 and m["success"]]
    spatial = np.array([m["task_time_steps"] for m in metas if m["suite"] == "libero_spatial"], float)
    got = tables["tier3"]["groups"]["libero_spatial"]["evaluation"]["metrics"]["task_mean"]["mae_t0"]["value"]
    assert got == pytest.approx(np.mean(np.abs(spatial - np.mean(fit))))


def test_geometry_baseline_skips_rollouts_without_complete_geometry(tables):
    groups = tables["tier3"]["groups"]
    # libero_spatial has full geometry: scored with the others.
    assert "geometry" in groups["libero_spatial"]["evaluation"]["metrics"]
    assert "geometry" not in groups["libero_spatial"]
    # libero_10's fixture has no pose: no geometry score, and the result says so.
    assert "geometry" not in groups["libero_10"]["evaluation"]["metrics"]
    assert groups["libero_10"]["geometry"]["evaluation"] is None
    assert groups["libero_10"]["geometry"]["n_skipped_rollouts"] == 40
    # Pooled: scored on the libero_spatial rollouts only, against task_mean on the same rollouts.
    pooled = groups["all"]["geometry"]
    assert pooled["n_rollouts"] == 40 and pooled["n_skipped_rollouts"] == 40
    assert pooled["skipped_tasks"] == ["libero_10/0", "libero_10/1"]
    assert pooled["evaluation"]["n_scenes"] == 40
    assert "geometry" in pooled["evaluation"]["difference"]


def test_command_writes_tier2_and_tier3_tables(root, tmp_path):
    out = tmp_path / "transfer"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "transfer", str(root), "--out", str(out),
         "--cache", str(tmp_path / "cache"), "--n-boot", "50", "--workers", "1"],
        check=True, capture_output=True,
    )
    tier3 = json.loads((out / "tier3_table.json").read_text())
    assert set(tier3["groups"]) == {"all", "libero_spatial", "libero_10"}
    assert "point_probe" in json.loads((out / "tier2_table.json").read_text())["groups"]["all"]["evaluation"]["metrics"]
    md = (out / "tier3_table.md").read_text()
    assert "## libero_10" in md and "geometry: not scored" in md and "skipped (libero_10/0, libero_10/1)" in md


def test_point_probe_ranks_scenes_of_unseen_tasks_with_planted_signal(tables):
    metrics = tables["tier2"]["groups"]["all"]["evaluation"]["metrics"]
    assert metrics["point_probe"]["spearman_within_t0"]["value"] > 0.8
    assert metrics["shuffled_label"]["spearman_within_t0"]["value"] < 0.3
