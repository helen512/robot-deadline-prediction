"""Perturbed scenes of the other suites (plandoc/2026-12-01-deadline-perturbed-suites-plan.md): which
object moves, how far, and the records that keep only some VLM layers. A stand-in for LIBERO's problem
env replaces the simulator."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from time_probe.analysis.dataset import FeatureSpec, _read_record
from time_probe.manifest import PERTURBED_SCENE_BASE, PILOT_RADII, jobs_for, split_of
from time_probe.rollout import keep_vlm_layers
from time_probe.scene import CLEARANCE, NOT_PERTURBED, jitter_object_xy, perturbed_object, scene_rng


def fake_inner(objects: dict, obj_of_interest, fixtures: dict | None = None):
    """objects / fixtures: name -> (x, y, horizontal radius)."""
    everything = {**objects, **(fixtures or {})}
    names = list(everything)
    return SimpleNamespace(
        obj_of_interest=list(obj_of_interest),
        objects_dict={n: SimpleNamespace(horizontal_radius=r) for n, (_, _, r) in objects.items()},
        fixtures_dict={n: SimpleNamespace(horizontal_radius=r) for n, (_, _, r) in (fixtures or {}).items()},
        obj_body_id={n: i for i, n in enumerate(names)},
        sim=SimpleNamespace(data=SimpleNamespace(
            body_xpos=np.array([[x, y, 0.9] for x, y, _ in everything.values()]),
            body_xquat=np.tile([1.0, 0, 0, 0], (len(names), 1)))),
    )


SPATIAL = {"akita_black_bowl_1": (0.0, 0.0, 0.04), "plate_1": (0.0, 0.25, 0.05), "ramekin_1": (0.2, 0.0, 0.03)}


def test_spatial_moves_the_plate_not_the_bowl_named_by_its_position():
    inner = fake_inner(SPATIAL, ["akita_black_bowl_1", "plate_1"])
    assert perturbed_object(inner, "libero_spatial") == "plate_1"


def test_other_suites_move_the_first_object_of_interest():
    inner = fake_inner({"moka_pot_1": (0, 0, 0.05)}, ["moka_pot_1"], {"flat_stove_1": (0.3, 0, 0.1)})
    assert perturbed_object(inner, "libero_10") == "moka_pot_1"


def test_landmark_and_fixture_tasks_are_left_out_and_left_right_plates_stay():
    inner = fake_inner(SPATIAL, ["akita_black_bowl_1", "plate_1"])
    assert perturbed_object(inner, "libero_spatial", 8) is None  # "the bowl next to the plate"
    assert perturbed_object(inner, "libero_spatial", 1) == "plate_1"
    plates = {"plate_1": (0, -0.1, 0.05), "plate_2": (0, 0.1, 0.05), "white_yellow_mug_1": (0.1, 0, 0.04)}
    inner = fake_inner(plates, ["plate_1", "plate_2", "white_yellow_mug_1"])
    assert perturbed_object(inner, "libero_10", 4) == "white_yellow_mug_1"  # "the left plate"


def test_fixture_only_tasks_have_nothing_to_move():
    inner = fake_inner({"plate_1": (0, 0, 0.05)}, ["flat_stove_1"], {"flat_stove_1": (0.3, 0, 0.1)})
    assert perturbed_object(inner, "libero_goal") is None
    inner = fake_inner({"plate_1": (0, 0, 0.05)}, ["wooden_cabinet_1_middle_region"])
    assert perturbed_object(inner, "libero_goal") is None


@pytest.mark.parametrize("radius", PILOT_RADII)
def test_jitter_stays_within_the_radius_and_clear_of_other_objects(radius):
    inner = fake_inner(SPATIAL, ["akita_black_bowl_1", "plate_1"], {"wooden_cabinet_1": (-0.3, 0.3, 0.1)})
    stock = np.array(SPATIAL["plate_1"][:2])
    for scene in range(50):
        xy, _ = jitter_object_xy(inner, scene_rng("libero_spatial", 0, scene), "plate_1", radius)
        assert np.all(np.abs(xy - stock) <= radius + 1e-12)
        for name, (x, y, r) in {**SPATIAL, "wooden_cabinet_1": (-0.3, 0.3, 0.1)}.items():
            if name != "plate_1":
                assert np.linalg.norm(xy - [x, y]) >= 0.05 + r + CLEARANCE - 1e-12


def test_jitter_never_crowds_more_than_the_stock_scene():
    # The ramekin starts closer to the plate than the clearance allows: a move may not bring it closer.
    objs = {"plate_1": (0.0, 0.0, 0.05), "ramekin_1": (0.07, 0.0, 0.03)}
    inner = fake_inner(objs, ["plate_1"])
    for scene in range(50):
        xy, _ = jitter_object_xy(inner, scene_rng("libero_goal", 3, scene), "plate_1", 0.05)
        assert np.linalg.norm(xy - [0.07, 0.0]) >= 0.07 - 1e-12


def test_jitter_is_reproducible_per_scene():
    inner = fake_inner(SPATIAL, ["akita_black_bowl_1", "plate_1"])
    a, _ = jitter_object_xy(inner, scene_rng("libero_spatial", 1, 1003), "plate_1", 0.1)
    b, _ = jitter_object_xy(inner, scene_rng("libero_spatial", 1, 1003), "plate_1", 0.1)
    assert np.array_equal(a, b)


def test_pilot_jobs():
    jobs = jobs_for("deadline_pilot")
    assert {j["suite"] for j in jobs} == {"libero_spatial", "libero_goal", "libero_10"}
    assert {j["jitter_radius"] for j in jobs} == set(PILOT_RADII)
    assert all(j["perturb"] and j["scene_id"] >= PERTURBED_SCENE_BASE for j in jobs)
    assert {j["split"] for j in jobs} == {"suite_train"}
    for j in jobs:  # no pilot task is one left out of the perturbed scenes
        assert j["task_id"] not in NOT_PERTURBED[j["suite"]]


def test_perturbed_suite_splits_by_scene_number():
    assert split_of("libero_spatial", 0, PERTURBED_SCENE_BASE + 29) == "suite_train"
    assert split_of("libero_spatial", 0, PERTURBED_SCENE_BASE + 30) == "suite_test"
    assert split_of("libero_spatial", 0, 5, perturb=False) == "tier3"


def test_keep_layers_zeroes_the_rest_and_keeps_the_shape():
    vlm = np.ones((3, 18, 4, 8), dtype=np.float16)
    arrays, meta = keep_vlm_layers({"vlm": vlm, "state": np.zeros(3)}, {"rollout_id": "x"}, [17, 5, 10, 11])
    assert arrays["vlm"].shape == vlm.shape
    assert meta["kept_vlm_layers"] == [5, 10, 11, 17]
    kept = arrays["vlm"][:, [5, 10, 11, 17]]
    assert np.all(kept == 1) and arrays["vlm"].sum() == kept.sum()
    assert np.all(vlm == 1)  # the input is not changed
    with pytest.raises(ValueError):
        keep_vlm_layers({"vlm": vlm}, {}, [18])


def test_readers_refuse_a_zeroed_layer(tmp_path):
    vlm = np.ones((2, 18, 4, 8), dtype=np.float16)
    arrays, meta = keep_vlm_layers({"vlm": vlm}, {"rollout_id": "x"}, [5, 11, 17])
    path = tmp_path / "x.npz"
    np.savez(path, meta=np.array(json.dumps(meta)), infer_step=np.array([0, 10]), **arrays)
    _, feats = _read_record(str(path), (FeatureSpec(layer=11, pool="wrist"),))
    assert np.all(feats[0] == 1)
    with pytest.raises(ValueError, match="zeroed"):
        _read_record(str(path), (FeatureSpec(layer=10, pool="wrist"),))
