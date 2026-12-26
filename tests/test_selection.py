"""Feature selection on validation scenes: the layer x pooling sweep, the layer concatenation and the
action-expert probe (plan: Features)."""

import csv
import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest

from time_probe.analysis.dataset import FeatureSpec, load_dataset
from time_probe.analysis.probes import scene_folds
from time_probe.analysis.selection import read_chosen, run_selection, selection_rollouts, write_selection
from time_probe.analysis.splits import successful
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.manifest import split_of

PLANTED = SyntheticSpec(
    tasks=(0, 1), scenes=range(160), signal_layer=13, signal_pool="wrist", expert_signal_layer=11, seed=3
)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp("planted")
    write_synthetic_dataset(root, PLANTED)
    return root


@pytest.fixture(scope="module")
def selection(planted):
    return run_selection(planted)


def test_sweep_picks_the_layer_and_pooling_with_the_planted_signal(selection):
    assert len(selection["sweep"]) == 18 * 4
    assert selection["best_single"]["features"] == [{"source": "vlm", "layer": 13, "pool": "wrist"}]
    assert {"source": "vlm", "layer": 13, "pool": "wrist"} in selection["chosen"]["features"]


def _poison_held_out_tiers(root):
    """Add a tier-3 record, then delete the activations and scramble the task times of every
    tier-1, tier-2 and tier-3 record."""
    src = next(root.glob("*_t0_s0110_n0_h10.json"))
    meta = json.loads(src.read_text())
    meta.update(rollout_id="libero_spatial_t0_stock00_n0_h10", suite="libero_spatial", perturb=False)
    (root / f"{meta['rollout_id']}.json").write_text(json.dumps(meta))
    for p in root.glob("*.json"):
        meta = json.loads(p.read_text())
        if split_of(meta["suite"], meta["task_id"], meta["scene_id"], meta["perturb"]) in ("fit", "val"):
            continue
        meta["task_time_steps"] = 1 if meta["success"] else None
        p.write_text(json.dumps(meta))
        p.with_suffix(".npz").unlink(missing_ok=True)


def test_selection_never_reads_tier_1_2_or_3_data(tmp_path):
    spec = SyntheticSpec(tasks=(0, 7), scenes=range(110, 170), seed=4)
    clean, poisoned = tmp_path / "clean", tmp_path / "poisoned"
    write_synthetic_dataset(clean, spec)
    write_synthetic_dataset(poisoned, spec)
    _poison_held_out_tiers(poisoned)
    assert run_selection(poisoned)["sweep"] == run_selection(clean)["sweep"]


def test_cross_validation_folds_never_split_a_scene(planted):
    ds = load_dataset(planted, keep=selection_rollouts)
    train = ds.steps(successful(ds.rollouts, "fit"))
    fold = scene_folds(train, n_folds=5)
    scenes = train.scene_groups
    assert all(len(np.unique(fold[scenes == g])) == 1 for g in np.unique(scenes))
    # Scene ids repeat across tasks; a scene is (task, scene id), and folds mix them freely.
    assert set(fold) == set(range(5))
    assert any(len(np.unique(fold[train.scene_id == s])) > 1 for s in np.unique(train.scene_id))


def test_concatenation_of_layers_5_11_17_is_compared_under_the_best_pooling(selection):
    concat = selection["concat"]
    assert concat["features"] == [{"source": "vlm", "layer": l, "pool": "wrist"} for l in (5, 11, 17)]
    # None of the concatenated layers holds the planted signal, so the single layer stays chosen.
    assert concat["val_mae"] > selection["best_single"]["val_mae"]
    assert selection["chosen"]["features"] == selection["best_single"]["features"]


def test_action_expert_probe_is_reported_per_layer_and_for_all_three(selection):
    by_name = {r["name"]: r for r in selection["expert"]}
    assert set(by_name) == {"expert_L05_tokens", "expert_L11_tokens", "expert_L17_tokens", "expert_L05+L11+L17_tokens"}
    assert by_name["expert_L11_tokens"]["features"] == [{"source": "expert", "layer": 11, "pool": "tokens"}]
    # The signal is planted at expert layer 11 only.
    task_mean = selection["task_mean"]["val_mae_t0"]
    assert by_name["expert_L11_tokens"]["val_mae_t0"] < 0.5 * task_mean
    assert by_name["expert_L05_tokens"]["val_mae_t0"] > 0.9 * task_mean


def test_command_writes_the_sweep_and_a_chosen_spec_later_steps_can_load(tmp_path):
    root, cache, out = tmp_path / "data", tmp_path / "cache", tmp_path / "selection"
    write_synthetic_dataset(root, dataclasses.replace(PLANTED, scenes=range(120, 200)))
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "select", str(root), "--out", str(out), "--cache", str(cache)],
        check=True,
    )
    with open(out / "sweep.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 72 and {"layer", "pool", "val_mae"} <= set(rows[0])
    chosen = read_chosen(out / "chosen.json")
    assert FeatureSpec(layer=13, pool="wrist") in chosen
    # The chosen features are extracted for every rollout into the dataset's cache.
    for p in root.glob("*.npz"):
        p.unlink()
    ds = load_dataset(root, chosen, cache_dir=cache)
    assert len(ds.steps(successful(ds.rollouts, "tier1"), chosen)) > 0


def test_a_feature_chosen_by_hand_is_not_overwritten(selection, tmp_path):
    chosen = tmp_path / "chosen.json"
    by_hand = {"features": [{"source": "vlm", "layer": 2, "pool": "text"}], "chosen_by": "user"}
    chosen.write_text(json.dumps(by_hand))
    write_selection(selection, tmp_path)
    assert json.loads(chosen.read_text()) == by_hand
    assert (tmp_path / "selection.json").exists()
    chosen.unlink()
    write_selection(selection, tmp_path)
    assert read_chosen(chosen) == (FeatureSpec(layer=13, pool="wrist"),)
