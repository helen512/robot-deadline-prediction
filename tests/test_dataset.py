"""Loading records into per-inference-step features and labels, with the feature cache."""

import json

import numpy as np

from time_probe.analysis.dataset import FeatureSpec, load_dataset
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

SPEC = SyntheticSpec(tasks=(0, 1), scenes=range(158, 162), fail_rate=0.3, seed=5)
F = FeatureSpec(layer=3, pool="wrist")  # pool index 2


def test_steps_hold_the_chosen_activation_and_remaining_time(tmp_path):
    write_synthetic_dataset(tmp_path, SPEC)
    ds = load_dataset(tmp_path, [F])
    for row, rid in enumerate(ds.rollouts["rollout_id"]):
        meta = json.loads((tmp_path / f"{rid}.json").read_text())
        with np.load(tmp_path / f"{rid}.npz") as z:
            vlm, infer_step = z["vlm"], z["infer_step"]
        steps = ds.steps(ds.rollouts["rollout_id"] == rid, F)
        np.testing.assert_array_equal(steps.X, vlm[:, 3, 2].astype(np.float32))
        np.testing.assert_array_equal(steps.t, infer_step)
        if meta["success"]:
            np.testing.assert_array_equal(steps.remaining, meta["task_time_steps"] - infer_step)
        else:
            assert np.isnan(steps.remaining).all()
        assert ds.rollouts.loc[row, "split"] == ("val" if meta["scene_id"] < 160 else "tier1")


def test_cached_features_load_without_the_records(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "cache"
    write_synthetic_dataset(data, SPEC)
    first = load_dataset(data, [F], cache_dir=cache)
    for p in data.glob("*.npz"):
        p.unlink()
    again = load_dataset(data, [F], cache_dir=cache)
    np.testing.assert_array_equal(again.features[F.key], first.features[F.key])
    np.testing.assert_array_equal(again.step_t, first.step_t)


def test_cache_is_rebuilt_when_the_records_change(tmp_path):
    data, cache = tmp_path / "data", tmp_path / "cache"
    write_synthetic_dataset(data, SPEC)
    load_dataset(data, [F], cache_dir=cache)
    write_synthetic_dataset(data, SyntheticSpec(tasks=(2,), scenes=range(1), seed=6))
    ds = load_dataset(data, [F], cache_dir=cache, workers=2)
    assert len(ds.rollouts) == 9
    assert len(ds.features[F.key]) == len(ds.step_t) == len(ds.step_rollout)
    assert set(ds.step_rollout) == set(range(9))


def test_expert_features_keep_the_action_tokens_separate(tmp_path):
    write_synthetic_dataset(tmp_path, SPEC)
    E = FeatureSpec(source="expert", layer=11, pool="tokens")  # expert layer index 1
    ds = load_dataset(tmp_path, [F, E])
    rid = ds.rollouts["rollout_id"][0]
    with np.load(tmp_path / f"{rid}.npz") as z:
        expert = z["expert"]
    steps = ds.steps(ds.rollouts["rollout_id"] == rid, (E, F))
    K = len(expert)
    np.testing.assert_array_equal(steps.X[:, : 50 * 8], expert[:, 1].reshape(K, 50 * 8).astype(np.float32))
    assert steps.X.shape == (K, 50 * 8 + 16)


def test_embed_features_read_the_initial_tokens_under_one_pooling(tmp_path):
    write_synthetic_dataset(tmp_path, SPEC)
    I = FeatureSpec(source="embed", layer=0, pool="text")  # pool index 3
    assert I.key == "embed_L00_text"
    ds = load_dataset(tmp_path, [I])
    rid = ds.rollouts["rollout_id"][0]
    with np.load(tmp_path / f"{rid}.npz") as z:
        embed = z["embed"]
    np.testing.assert_array_equal(ds.steps(ds.rollouts["rollout_id"] == rid, I).X, embed[:, 3].astype(np.float32))


def test_embed_features_exist_only_at_layer_0():
    import pytest

    with pytest.raises(ValueError):
        FeatureSpec(source="embed", layer=1, pool="global")
