"""Seam-1 tests: the rollout runner and rollout record, with the real policy and simulator.

Run inside the lerobot-libero pixi env on one GPU, e.g.
  CUDA_VISIBLE_DEVICES=0 pixi run --manifest-path <libero_ws>/pixi.toml python -m pytest tests -m gpu
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[1]

# data/ is git-ignored, so a git worktree (<repo>/.claude/worktrees/<name>) reads the main checkout's copy.
_DATA_ROOTS = [REPO] + ([REPO.parents[2]] if REPO.parent.name == "worktrees" else [])
BULK = next((r / "data/bulk/rollouts" for r in _DATA_ROOTS if (r / "data/bulk/rollouts").exists()), REPO / "data/bulk/rollouts")

# A perturbed libero_object scene the policy solves in under 100 control steps (bulk record: 93).
FAST_SCENE = dict(suite="libero_object", task_id=9, scene_id=39, init_state_id=39, perturb=True)


def load_record(out_dir: Path, rollout_id: str) -> tuple[dict, np.lib.npyio.NpzFile]:
    meta = json.loads((out_dir / f"{rollout_id}.json").read_text())
    return meta, np.load(out_dir / f"{rollout_id}.npz")


@pytest.fixture(scope="module")
def policy():
    from time_probe.policy import ActivationRecorder, load_policy

    bundle = load_policy(suite="libero_object")
    return bundle, ActivationRecorder(bundle.policy)


def _run_and_save(policy, out_dir: Path, max_steps: int | None = None, **job_fields):
    from time_probe.env import ProbeEnv
    from time_probe.rollout import Job, run_rollout, save_rollout
    from time_probe.scene import TARGET_RECT

    bundle, recorder = policy
    job = Job(target_rect=TARGET_RECT, **job_fields)
    env = ProbeEnv(job.suite, job.task_id)
    try:
        if max_steps is not None:
            env.max_steps = max_steps
        meta, arrays = run_rollout(env, bundle, recorder, job)
    finally:
        env.close()
    save_rollout(out_dir, meta, arrays)
    return load_record(out_dir, job.rollout_id)


@pytest.fixture(scope="module")
def object_record(policy, tmp_path_factory):
    """A full perturbed libero_object rollout at execution horizon 10, read back from disk."""
    out = tmp_path_factory.mktemp("rollouts")
    return _run_and_save(
        policy, out, rollout_id="libero_object_t9_s0039_n0_h10", noise_seed=0, execution_horizon=10, **FAST_SCENE
    )


@pytest.fixture(scope="module")
def step_limit_record(policy, tmp_path_factory):
    """A stock libero_10 rollout at execution horizon 25, cut off by a 60-step limit."""
    out = tmp_path_factory.mktemp("rollouts")
    return _run_and_save(
        policy,
        out,
        max_steps=60,
        rollout_id="libero_10_t3_stock00_n0_h25",
        suite="libero_10",
        task_id=3,
        scene_id=0,
        init_state_id=0,
        perturb=False,
        noise_seed=0,
        execution_horizon=25,
    )


@pytest.fixture(params=["object_record", "step_limit_record"])
def record(request):
    return request.getfixturevalue(request.param)


# ---- scenes -------------------------------------------------------------------------------

SCENE_TASKS = (0, 9)
SCENE_IDS = range(4)
SETTLE_TOL_M = 0.01


@pytest.fixture(scope="module", params=SCENE_TASKS)
def object_env(request):
    from time_probe.env import ProbeEnv

    env = ProbeEnv("libero_object", request.param)
    yield env
    env.close()


def _settled_xy(env) -> dict[str, np.ndarray]:
    return dict(zip(env.object_names(), env.object_poses()[:, :2]))


def _perturbed_scene(env, scene_id: int):
    from time_probe.scene import TARGET_RECT, scene_rng

    _, scene = env.reset_scene(scene_id, scene_rng("libero_object", env.task_id, scene_id), TARGET_RECT)
    return scene, _settled_xy(env)


def test_same_suite_task_and_scene_id_give_the_same_target_position(object_env):
    first = [_perturbed_scene(object_env, s)[0]["sampled_target_xy"] for s in SCENE_IDS]
    again = [_perturbed_scene(object_env, s)[0]["sampled_target_xy"] for s in SCENE_IDS]
    assert first == again
    assert len({tuple(xy) for xy in first}) == len(first), "different scene ids should give different positions"


def test_target_lies_inside_the_rectangle_and_clears_other_objects_and_the_basket(object_env):
    from time_probe.scene import TARGET_RECT

    inner = object_env.inner
    target, basket = inner.obj_of_interest[0], inner.obj_of_interest[1]
    r_target = inner.objects_dict[target].horizontal_radius
    x0, x1, y0, y1 = TARGET_RECT
    for s in SCENE_IDS:
        scene, settled = _perturbed_scene(object_env, s)
        x, y = scene["sampled_target_xy"]
        assert x0 <= x <= x1 and y0 <= y <= y1, (s, x, y)
        assert np.linalg.norm(settled[target] - [x, y]) < SETTLE_TOL_M, (s, "target slid while settling")
        object_env.reset_scene(s)  # the same stock scene, unperturbed
        stock = _settled_xy(object_env)
        for name, xy in stock.items():
            if name == target:
                continue
            # Spec: 2 cm between footprints, 12 cm between target and basket centres.
            need = 0.12 if name == basket else r_target + inner.objects_dict[name].horizontal_radius + 0.02
            assert np.linalg.norm(np.array([x, y]) - xy) >= need - SETTLE_TOL_M, (s, name)


def test_non_target_objects_keep_their_stock_positions_after_settling(object_env):
    target = object_env.inner.obj_of_interest[0]
    for s in SCENE_IDS:
        object_env.reset_scene(s)
        stock = _settled_xy(object_env)
        _, perturbed = _perturbed_scene(object_env, s)
        for name in stock:
            if name != target:
                assert np.linalg.norm(perturbed[name] - stock[name]) < SETTLE_TOL_M, (s, name)


# ---- rollout records ----------------------------------------------------------------------


def test_inference_steps_are_spaced_by_the_execution_horizon(record):
    meta, arrays = record
    h = meta["execution_horizon"]
    np.testing.assert_array_equal(arrays["infer_step"], np.arange(0, meta["control_steps"], h))


def test_activation_shapes_match_the_documented_record_format(record):
    _, arrays = record
    k = len(arrays["infer_step"])
    assert arrays["vlm"].shape == (k, 18, 4, 2048) and arrays["vlm"].dtype == np.float16
    assert arrays["embed"].shape == (k, 4, 2048) and arrays["embed"].dtype == np.float16
    assert arrays["expert"].shape == (k, 3, 50, 1024) and arrays["expert"].dtype == np.float16
    assert arrays["chunk"].shape == (k, 50, 7)
    assert arrays["images"].shape == (k, 2, 360, 360, 3) and arrays["images"].dtype == np.uint8
    assert arrays["state"].shape == (k, 8)
    assert arrays["infer_ms"].shape == (k,)


def test_metadata_agrees_with_the_arrays(record):
    meta, arrays = record
    assert json.loads(str(arrays["meta"])) == meta
    k = len(arrays["infer_step"])
    t = meta["control_steps"]
    assert meta["inference_calls"] == k
    assert meta["chunk_size"] == arrays["chunk"].shape[1] == 50
    assert meta["pools"] == ["global", "agentview", "wrist", "text"]
    assert meta["expert_layers"] == [5, 11, 17]
    assert len(arrays["action"]) == len(arrays["success"]) == t
    for key in ("sim_state", "object_pose", "eef_pos", "gripper_qpos"):
        assert len(arrays[key]) == t + 1, key
    assert arrays["object_pose"].shape[1] == len(meta["object_names"])


def test_each_control_step_runs_25_physics_steps(record):
    meta, _ = record
    assert meta["physics_steps"] == 25 * meta["control_steps"]


def test_task_time_is_the_first_control_step_with_the_success_flag(object_record):
    meta, arrays = object_record
    assert meta["success"] is True
    first = int(np.argmax(arrays["success"])) + 1  # steps counted from the first policy action
    assert meta["task_time_steps"] == first == meta["control_steps"] == len(arrays["success"])
    assert meta["task_time_s"] == pytest.approx(first / 20)


def test_rollouts_that_reach_the_step_limit_are_marked_failed(step_limit_record):
    meta, arrays = step_limit_record
    assert meta["max_steps"] == 60 == meta["control_steps"]
    assert not arrays["success"].any()
    assert meta["success"] is False
    assert meta["task_time_steps"] is None and meta["task_time_s"] is None


def assert_activations_match(got: dict, stored) -> None:
    """Re-extracted activations equal the stored ones within float16 rounding."""
    for key in ("vlm", "embed", "expert"):
        if key not in stored:  # records collected before the embed hook existed
            continue
        a = got[key].astype(np.float32)
        b = stored[key].astype(np.float32)
        assert a.shape == b.shape, key
        # float16 has a 2**-11 relative step; allow a few steps of accumulated GPU rounding.
        np.testing.assert_allclose(a, b, rtol=4 * 2**-11, atol=1e-3, err_msg=key)
    np.testing.assert_allclose(got["chunk"], stored["chunk"], rtol=1e-3, atol=1e-3, err_msg="chunk")


def test_reextracting_activations_from_saved_inputs_reproduces_stored_ones(policy, object_record):
    from time_probe.rollout import reextract_activations

    meta, arrays = object_record
    bundle, recorder = policy
    got = reextract_activations(bundle, recorder, meta, arrays["images"], arrays["state"])
    assert_activations_match(got, arrays)


def test_expert_activations_need_the_rollouts_noise_seed_but_vlm_activations_do_not(policy, object_record):
    from time_probe.rollout import reextract_activations

    meta, arrays = object_record
    bundle, recorder = policy
    got = reextract_activations(bundle, recorder, {**meta, "noise_seed": 12345}, arrays["images"], arrays["state"])
    np.testing.assert_allclose(got["vlm"].astype(np.float32), arrays["vlm"].astype(np.float32), rtol=4 * 2**-11, atol=1e-3)
    np.testing.assert_allclose(got["embed"].astype(np.float32), arrays["embed"].astype(np.float32), rtol=4 * 2**-11, atol=1e-3)
    assert not np.allclose(got["expert"].astype(np.float32), arrays["expert"].astype(np.float32), rtol=0.05, atol=0.05)


def test_backfilling_a_record_stripped_of_embed_reproduces_what_collection_recorded(policy, object_record, tmp_path):
    from time_probe.rollout import backfill_embed, policy_extractor, save_rollout

    meta, arrays = object_record
    stripped = {k: arrays[k] for k in arrays.files if k not in ("meta", "embed")}
    save_rollout(tmp_path, meta, stripped)
    bundle, recorder = policy

    result = backfill_embed(tmp_path, [meta["rollout_id"]], policy_extractor(bundle, recorder))

    assert (result.filled, result.skipped, result.rejected) == (1, 0, {})
    assert result.max_deviation <= 1
    _, filled = load_record(tmp_path, meta["rollout_id"])
    assert filled["embed"].dtype == np.float16
    np.testing.assert_allclose(
        filled["embed"].astype(np.float32), arrays["embed"].astype(np.float32), rtol=4 * 2**-11, atol=1e-3
    )
    for key, value in stripped.items():
        np.testing.assert_array_equal(filled[key], value, err_msg=key)


def test_reextraction_reproduces_a_bulk_record_collected_in_another_process(policy):
    from time_probe.rollout import reextract_activations

    rid = "libero_object_t9_s0039_n0_h10"
    if not (BULK / f"{rid}.json").exists():
        pytest.skip(f"bulk record {rid} not on disk")
    meta, arrays = load_record(BULK, rid)
    bundle, recorder = policy
    got = reextract_activations(bundle, recorder, meta, arrays["images"], arrays["state"])
    assert_activations_match(got, arrays)
