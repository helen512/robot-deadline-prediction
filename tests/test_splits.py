"""Which rollouts are fitted on, scored, and counted in success rates."""

import json

import numpy as np
import pytest

from time_probe.analysis.dataset import load_dataset
from time_probe.analysis.splits import success_rates, successful
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.analysis.tier1 import tier1_table

# Plan: per seen task, scenes 0-127 fit, 128-159 validation, 160-199 tier 1.
SPLIT_SCENES = {"fit": range(0, 128), "val": range(128, 160), "tier1": range(160, 200)}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("splits")
    # Extra noise seeds on tier-1 scenes as in the plan, and also on some fit scenes so the
    # never-train rule has something to exclude.
    spec = SyntheticSpec(tasks=(0, 1), extra_seed_scenes=range(0, 180), fail_rate=0.3, seed=3)
    write_synthetic_dataset(root, spec)
    metas = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
    return root, load_dataset(root), metas


def _scenes(ds, mask):
    r = ds.rollouts[mask]
    return set(zip(r["task_id"], r["scene_id"]))


def test_no_scene_in_two_splits(data):
    _, ds, _ = data
    sets = {s: _scenes(ds, successful(ds.rollouts, s)) for s in SPLIT_SCENES}
    for split, scenes in sets.items():
        assert scenes and {sid for _, sid in scenes} <= set(SPLIT_SCENES[split])
    assert not sets["fit"] & sets["val"] and not sets["fit"] & sets["tier1"] and not sets["val"] & sets["tier1"]
    # Every rollout of a scene, whatever its noise seed, has that scene's split.
    assert (ds.rollouts.groupby(["task_id", "scene_id"])["split"].nunique() == 1).all()


def test_extra_noise_seed_rollouts_never_trained_on(data):
    _, ds, metas = data
    assert any(m["noise_seed"] != 0 and m["scene_id"] < 128 and m["success"] for m in metas)
    fit = ds.rollouts[successful(ds.rollouts, "fit")]
    assert (fit["noise_seed"] == 0).all()
    expected = {m["rollout_id"] for m in metas if m["scene_id"] < 128 and m["noise_seed"] == 0 and m["success"]}
    assert set(fit["rollout_id"]) == expected


def test_failed_rollouts_not_fitted_or_scored_but_counted_in_success_rates(data):
    root, ds, metas = data
    for split in SPLIT_SCENES:
        assert ds.rollouts[successful(ds.rollouts, split)]["success"].all()
        assert not np.isnan(ds.steps(successful(ds.rollouts, split)).remaining).any()

    seed0 = [m for m in metas if m["noise_seed"] == 0]
    for split, scenes in SPLIT_SCENES.items():
        ms = [m for m in seed0 if m["scene_id"] in scenes]
        assert any(not m["success"] for m in ms)
        assert success_rates(ds.rollouts)[split] == {
            "n_rollouts": len(ms),
            "n_success": sum(m["success"] for m in ms),
            "success_rate": sum(m["success"] for m in ms) / len(ms),
        }

    result = tier1_table(ds, n_boot=20)
    assert result["evaluation"]["n_rollouts"] == sum(m["success"] for m in seed0 if m["scene_id"] >= 160)
    assert result["n_fit_rollouts"] == sum(m["success"] for m in seed0 if m["scene_id"] < 128)
