"""Small synthetic rollout datasets in the rollout record format, for testing the analysis on CPU.

Every record has the keys, dtypes and leading shapes documented in `time_probe.rollout`; the
trailing sizes (activation width, image size, state size) are shrunk so a full split layout
fits in a few megabytes.

Task time of the rollout of task `k` on scene `s` with noise seed `n`:

    T = base_k + time_shift + scene_sd * z_s + scene_noise * e_s + seed_noise * e_sn

`z_s` is the scene's planted signal. The task embedding and the scene draws `z_s`, `e_s` depend
only on `seed`, the task and the scene, so datasets written with one seed at different execution
horizons (`horizon`, inference every `horizon` control steps; `time_shift` plants a horizon's
effect on task time) hold the same scenes, as the chunking experiment's rollouts do.
At each inference step, the activation at the signal layer and pool holds a task embedding, the elapsed control steps, and `signal * z_s` (scaled), each along
a fixed direction, plus unit Gaussian noise. Every other layer and pool is noise plus the task
embedding. If `expert_signal_layer` is set, the action-expert activation at that layer (its 50
tokens flattened) holds the same elapsed time and scene signal along directions of its own; the
expert is otherwise pure noise. So with `signal = 0` nothing in the activations distinguishes scenes of one task,
and `e_s` (per-scene noise) and `e_sn` are never visible. A rollout fails with probability
`fail_rate`; a failed rollout runs to the step limit and has no task time.

Positions stand still for the whole rollout: the basket and the gripper sit at fixed points, and
the target's x position is `TARGET_X0 + geometry_signal * TARGET_X_SCALE * z_s` (metadata
`target_xy`, `object_pose`). So the geometry baseline sees the scene signal whatever `signal` is.

Stock scenes of another suite (tier 3) are written with `suite` and `perturb=False` (rollout ids
`<suite>_t<task>_stock<NN>_n0_h10`), into the same directory as a libero_object dataset. With
`fixture_basket` the second object of interest is a fixture with no pose (as in some libero_10
tasks), so its geometry is NaN. Keep `seed` the same as the libero_object dataset's to keep the
activation directions, so a probe fitted on one transfers to the other.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..manifest import HORIZON, OBJECT
from ..policy import EXPERT_LAYERS, POOLS
from ..scene import TARGET_RECT

N_VLM_LAYERS = 18
CHUNK_SIZE = 50
EXPERT_WIDTH = 8  # per action token
MAX_STEPS = 280
# Along their directions, elapsed time and the scene signal stand well above the unit noise.
TIME_SCALE = 2.5  # control steps per unit
SCENE_SCALE = 10.0
TARGET_X0, TARGET_Y = -0.01, -0.13  # metres, inside scene.TARGET_RECT
TARGET_X_SCALE = 0.03
BASKET_XYZ = (0.0, 0.25, 0.0)
EEF_XYZ = (-0.15, 0.0, 0.25)


@dataclass(frozen=True)
class SyntheticSpec:
    tasks: tuple[int, ...] = (0, 1, 2)
    scenes: range = range(200)
    # Scenes that also get rollouts with each of `extra_seeds`.
    extra_seed_scenes: range = range(0)
    extra_seeds: tuple[int, ...] = (1, 2, 3, 4)
    signal: float = 1.0
    signal_layer: int = 9
    signal_pool: str = "global"
    expert_signal_layer: int | None = None  # one of EXPERT_LAYERS
    geometry_signal: float = 1.0
    scene_sd: float = 25.0
    scene_noise: float = 3.0
    seed_noise: float = 3.0
    fail_rate: float = 0.1
    width: int = 16
    seed: int = 0
    task_base: dict[int, float] = field(default_factory=dict)  # default: 100 + 15 * task
    suite: str = OBJECT
    perturb: bool = True  # False: stock scenes (tier 3)
    fixture_basket: bool = False  # the second object of interest has no pose (NaN geometry)
    horizon: int = HORIZON  # execution horizon
    time_shift: float = 0.0  # control steps added to every task time


def write_synthetic_dataset(out_dir: Path, spec: SyntheticSpec = SyntheticSpec()) -> list[str]:
    """Write one record per (task, scene, noise seed) into `out_dir`; return the rollout ids."""
    out_dir = Path(out_dir)
    rng = np.random.default_rng(spec.seed)
    directions = rng.standard_normal((3, spec.width))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    d_task, d_time, d_scene = directions
    pool_index = POOLS.index(spec.signal_pool)
    # A separate generator, so planting the expert signal leaves every other draw unchanged.
    e_time, e_scene = np.random.default_rng(spec.seed + 10_000).standard_normal((2, CHUNK_SIZE * EXPERT_WIDTH))
    e_time, e_scene = e_time / np.linalg.norm(e_time), e_scene / np.linalg.norm(e_scene)
    ids = []
    for task in spec.tasks:
        base = spec.task_base.get(task, 100.0 + 15.0 * task)
        task_emb = 2.0 * np.random.default_rng((spec.seed, task)).standard_normal(spec.width) + d_task * (base / 50.0)
        for scene in spec.scenes:
            z, e = np.random.default_rng((spec.seed, task, scene)).standard_normal(2)
            seeds = (0,) + (spec.extra_seeds if scene in spec.extra_seed_scenes else ())
            for noise_seed in seeds:
                task_time = base + spec.time_shift + spec.scene_sd * z + spec.scene_noise * e + spec.seed_noise * rng.standard_normal()
                task_time = int(np.clip(round(task_time), 20, MAX_STEPS - 1))
                success = bool(rng.random() >= spec.fail_rate)
                T = task_time if success else MAX_STEPS
                infer_step = np.arange(0, T, spec.horizon, dtype=np.int32)
                K = len(infer_step)
                vlm = rng.standard_normal((K, N_VLM_LAYERS, len(POOLS), spec.width)) + task_emb
                vlm[:, spec.signal_layer, pool_index] += (
                    np.outer(infer_step / TIME_SCALE, d_time) + SCENE_SCALE * spec.signal * z * d_scene
                )
                if spec.perturb:
                    rid = f"{spec.suite}_t{task}_s{scene:04d}_n{noise_seed}_h{spec.horizon}"
                else:
                    rid = f"{spec.suite}_t{task}_stock{scene:02d}_n{noise_seed}_h{spec.horizon}"
                target = (TARGET_X0 + spec.geometry_signal * TARGET_X_SCALE * z, TARGET_Y, 0.04)
                meta = _meta(rid, task, scene, noise_seed, task_time if success else None, T, K, target, spec.horizon)
                meta.update(suite=spec.suite, perturb=spec.perturb,
                            scene={"init_state_id": scene % 50, "perturbed": spec.perturb})
                if spec.fixture_basket:
                    meta["objects_of_interest"] = ["target_1", "fixture_1"]
                arrays = _arrays(rng, T, infer_step, vlm.astype(np.float16), spec.width, success, target)
                if spec.expert_signal_layer is not None:
                    planted = np.outer(infer_step / TIME_SCALE, e_time) + SCENE_SCALE * spec.signal * z * e_scene
                    i = EXPERT_LAYERS.index(spec.expert_signal_layer)
                    arrays["expert"][:, i] += planted.reshape(K, CHUNK_SIZE, EXPERT_WIDTH).astype(np.float16)
                _save(out_dir, meta, arrays)
                ids.append(rid)
    return ids


def _meta(rid, task, scene, noise_seed, task_time, T, K, target, horizon=HORIZON) -> dict:
    return {
        "rollout_id": rid,
        "suite": OBJECT,
        "task_id": task,
        "scene_id": scene,
        "init_state_id": scene % 50,
        "perturb": True,
        "noise_seed": noise_seed,
        "execution_horizon": horizon,
        "target_rect": list(TARGET_RECT),
        "policy": "synthetic",
        "task": f"synthetic_task_{task}",
        "instruction": f"synthetic task {task}",
        "chunk_size": CHUNK_SIZE,
        "num_denoising_steps": 10,
        "max_steps": MAX_STEPS,
        "success": task_time is not None,
        "task_time_steps": task_time,
        "task_time_s": None if task_time is None else task_time / 20,
        "control_steps": T,
        "physics_steps": 25 * T,
        "physics_steps_per_control_step": 25.0,
        "wall_s": 0.0,
        "inference_calls": K,
        "infer_ms_mean": 0.0,
        "object_names": ["target_1", "basket_1"],
        "target_object": "target_1",
        "objects_of_interest": ["target_1", "basket_1"],
        "target_xy": [float(target[0]), float(target[1])],
        "basket_xy": list(BASKET_XYZ[:2]),
        "eef_xyz_start": list(EEF_XYZ),
        "scene": {"init_state_id": scene % 50, "perturbed": True},
        "pools": list(POOLS),
        "expert_layers": list(EXPERT_LAYERS),
    }


def _arrays(rng, T, infer_step, vlm, width, success, target) -> dict:
    K = len(infer_step)
    done = np.zeros(T, dtype=bool)
    done[-1] = success
    object_pose = np.zeros((T + 1, 2, 7))
    object_pose[:, :, 3] = 1.0  # identity quaternion (wxyz)
    object_pose[:, 0, :3] = target
    object_pose[:, 1, :3] = BASKET_XYZ
    return {
        "sim_state": np.zeros((T + 1, 4)),
        "object_pose": object_pose,
        "eef_pos": np.tile(np.array(EEF_XYZ), (T + 1, 1)),
        "gripper_qpos": np.zeros((T + 1, 2)),
        "action": np.zeros((T, 7), dtype=np.float32),
        "success": done,
        "infer_step": infer_step,
        "images": np.zeros((K, 2, 4, 4, 3), dtype=np.uint8),
        "state": np.zeros((K, 8), dtype=np.float32),
        "vlm": vlm,
        "embed": vlm[:, 0],
        "expert": rng.standard_normal((K, len(EXPERT_LAYERS), CHUNK_SIZE, EXPERT_WIDTH)).astype(np.float16),
        "chunk": np.zeros((K, CHUNK_SIZE, 7), dtype=np.float32),
        "infer_ms": np.zeros(K, dtype=np.float32),
    }


def _save(out_dir: Path, meta: dict, arrays: dict) -> None:
    """Same layout as `time_probe.rollout.save_rollout` (not imported: it pulls in the simulator)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = meta["rollout_id"]
    tmp = out_dir / f".{rid}.tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, out_dir / f"{rid}.npz")
    (out_dir / f"{rid}.json").write_text(json.dumps(meta, indent=1))

