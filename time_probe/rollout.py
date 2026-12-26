"""Run one rollout and save it.

A rollout is described by a `Job`. It ends at the first control step where LIBERO's
success check fires, or at the suite's step limit. Task time is the number of
control steps executed up to and including that step.

Each rollout is saved as `<out>/<rollout_id>.npz` (arrays) plus `<out>/<rollout_id>.json`
(metadata, the same dict stored as `meta` inside the npz).

Arrays, with T control steps and K inference steps:
  sim_state     (T+1, S) float64  flattened MuJoCo state; row 0 is after the settle steps
  object_pose   (T+1, N, 7)       world position + wxyz quaternion per object (meta.object_names)
  eef_pos       (T+1, 3)
  gripper_qpos  (T+1, 2)
  action        (T, 7)            action applied at each control step
  success       (T,) bool         LIBERO's success flag after each control step
  infer_step    (K,) int          control step at which each inference happened
  images        (K, 2, H, W, 3)   agentview and wrist images given to the policy (before lerobot's flip)
  state         (K, 8)            robot state given to the policy
  vlm           (K, 18, 4, 2048)  float16, see time_probe.policy
  embed         (K, 4, 2048)      float16, input to VLM layer 0 (initial tokens), same pools
  expert        (K, 3, 50, 1024)  float16
  chunk         (K, 50, 7)        action chunk, normalized action space
  infer_ms      (K,)

Records collected before #13 lack `embed` unless backfilled (`backfill_embed`), and the
backfill fills it for the layer-0 set only.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
import torch

from .policy import EXPERT_LAYERS, POLICY_PATH, POOLS, ActivationRecorder, PolicyBundle
from .scene import FULL_RECT, scene_rng

if TYPE_CHECKING:  # importing the simulator is not needed to backfill or re-extract
    from .env import ProbeEnv

log = logging.getLogger(__name__)


@dataclass
class Job:
    rollout_id: str
    suite: str
    task_id: int
    scene_id: int
    init_state_id: int
    perturb: bool
    noise_seed: int
    execution_horizon: int
    # Sampling rectangle for a perturbed target. Jobs written before this field existed
    # (the first pilot) used FULL_RECT.
    target_rect: tuple[float, float, float, float] = FULL_RECT
    # Other suites' perturbed scenes: move scene.perturbed_object within this distance (m) of its
    # stock place instead of sampling the target inside target_rect.
    jitter_radius: float | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        fields = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if "target_rect" in fields:
            fields["target_rect"] = tuple(fields["target_rect"])
        return cls(**fields)


def _batched(x):
    """Add a leading batch axis to every array in a nested observation dict."""
    if isinstance(x, dict):
        return {k: _batched(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return x[None]
    return x


def _policy_batch(bundle: PolicyBundle, obs: dict, task: str) -> dict:
    """The policy's input batch for one observation, as lerobot-eval's rollout loop builds it.

    `obs` is either the env's raw observation (with `robot_state`) or saved inputs with the
    8-dim state as `agent_pos`; LiberoProcessorStep flips the images in both cases.
    """
    from lerobot.envs.utils import preprocess_observation

    batch = preprocess_observation(_batched(obs))
    batch["task"] = [task]
    batch = bundle.env_preprocessor(batch)
    return bundle.preprocessor(batch)


def _policy_action(bundle: PolicyBundle, obs: dict, task: str) -> np.ndarray:
    """Same processing chain as lerobot-eval's rollout loop, for one environment."""
    from lerobot.utils.constants import ACTION

    batch = _policy_batch(bundle, obs, task)
    with torch.inference_mode():
        action = bundle.policy.select_action(batch)
    action = bundle.postprocessor(action)
    action = bundle.env_postprocessor({ACTION: action})[ACTION]
    return action.to("cpu").numpy()[0]


def _robot_state(obs: dict) -> np.ndarray:
    """The 8-dim state lerobot's LiberoProcessorStep builds (position, axis-angle, gripper)."""
    from lerobot.processor.env_processor import LiberoProcessorStep

    quat = torch.from_numpy(obs["robot_state"]["eef"]["quat"][None]).float()
    axis_angle = LiberoProcessorStep()._quat2axisangle(quat)[0].numpy()
    return np.concatenate(
        [obs["robot_state"]["eef"]["pos"], axis_angle, obs["robot_state"]["gripper"]["qpos"]]
    ).astype(np.float32)


def run_rollout(env: ProbeEnv, bundle: PolicyBundle, recorder: ActivationRecorder, job: Job) -> tuple[dict, dict]:
    """Run `job` and return (meta, arrays)."""
    from lerobot.utils.random_utils import set_seed

    policy = bundle.policy
    policy.config.n_action_steps = job.execution_horizon
    policy.reset()
    set_seed(job.noise_seed)

    rng = scene_rng(job.suite, job.task_id, job.scene_id) if job.perturb else None
    obs, scene = env.reset_scene(job.init_state_id, rng, job.target_rect, job.jitter_radius)
    inner = env.inner
    recorder.records.clear()

    def snapshot():
        sim_state.append(inner.sim.get_state().flatten())
        object_pose.append(env.object_poses())
        eef_pos.append(np.asarray(obs["robot_state"]["eef"]["pos"], dtype=np.float64))
        gripper_qpos.append(np.asarray(obs["robot_state"]["gripper"]["qpos"], dtype=np.float64))

    sim_state, object_pose, eef_pos, gripper_qpos = [], [], [], []
    actions, successes = [], []
    infer_step, images, states = [], [], []
    snapshot()
    initial_object_pose = object_pose[0]

    sim_time0 = float(inner.sim.data.time)
    t0 = time.perf_counter()
    task_time = None
    for step in range(env.max_steps):
        if len(policy._action_queue) == 0:  # this step runs inference
            infer_step.append(step)
            images.append(np.stack([obs["pixels"]["image"], obs["pixels"]["image2"]]))
            states.append(_robot_state(obs))
        action = _policy_action(bundle, obs, env.task_description)
        obs, _, _, _, info = env.step(action)
        actions.append(action)
        successes.append(bool(info["is_success"]))
        snapshot()
        if info["is_success"]:
            task_time = step + 1
            break
    wall_s = time.perf_counter() - t0
    control_steps = len(actions)
    physics_steps = int(round((float(inner.sim.data.time) - sim_time0) / inner.sim.model.opt.timestep))

    records = recorder.records
    assert len(records) == len(infer_step), (len(records), len(infer_step))

    names = env.object_names()
    target = inner.obj_of_interest[0]
    container = inner.obj_of_interest[1] if len(inner.obj_of_interest) > 1 else None

    def start_xy(name):
        # Objects of interest can be fixtures (e.g. a cabinet in libero_10), which have no pose here.
        return initial_object_pose[names.index(name), :2].tolist() if name in names else None

    meta = {
        **asdict(job),
        "policy": POLICY_PATH,
        "task": env.task,
        "instruction": env.task_description,
        "chunk_size": int(policy.config.chunk_size),
        "num_denoising_steps": int(policy.config.num_inference_steps),
        "max_steps": env.max_steps,
        "success": task_time is not None,
        "task_time_steps": task_time,
        "task_time_s": None if task_time is None else task_time / env.control_freq,
        "control_steps": control_steps,
        "physics_steps": physics_steps,
        "physics_steps_per_control_step": physics_steps / control_steps,
        "wall_s": wall_s,
        "inference_calls": len(records),
        "infer_ms_mean": float(np.mean([r["infer_ms"] for r in records])),
        "object_names": names,
        "target_object": target,
        "objects_of_interest": list(inner.obj_of_interest),
        "target_xy": start_xy(target),
        "basket_xy": start_xy(container),
        "eef_xyz_start": eef_pos[0].tolist(),
        "scene": scene,
        "pools": list(POOLS),
        "expert_layers": list(EXPERT_LAYERS),
    }
    arrays = {
        "sim_state": np.stack(sim_state),
        "object_pose": np.stack(object_pose),
        "eef_pos": np.stack(eef_pos),
        "gripper_qpos": np.stack(gripper_qpos),
        "action": np.stack(actions).astype(np.float32),
        "success": np.array(successes, dtype=bool),
        "infer_step": np.array(infer_step, dtype=np.int32),
        "images": np.stack(images),
        "state": np.stack(states),
        "vlm": np.stack([r["vlm"] for r in records]),
        "embed": np.stack([r["embed"] for r in records]),
        "expert": np.stack([r["expert"] for r in records]),
        "chunk": np.stack([r["chunk"] for r in records]),
        "infer_ms": np.array([r["infer_ms"] for r in records], dtype=np.float32),
    }
    return meta, arrays


def reextract_activations(
    bundle: PolicyBundle, recorder: ActivationRecorder, meta: dict, images: np.ndarray, state: np.ndarray
) -> dict[str, np.ndarray]:
    """Recompute a rollout's activations from its saved policy inputs.

    `images` (K, 2, H, W, 3) and `state` (K, 8) are the record's arrays; the prompt is
    `meta["instruction"]`. They go through the same processors as during the rollout.
    Returns `vlm`, `embed`, `expert` and `chunk` stacked over the K inference steps.

    VLM activations depend only on the inputs. Expert activations and the chunk also depend
    on the denoising noise, which the policy draws from torch's CUDA generator once per
    inference. The rollout seeds that generator with `noise_seed` and nothing else draws from
    it, so replaying every inference in order after the same seed reproduces each draw.
    """
    from lerobot.utils.random_utils import set_seed

    set_seed(meta["noise_seed"])
    recorder.records.clear()
    for k in range(len(images)):
        obs = {"pixels": {"image": images[k, 0], "image2": images[k, 1]}, "agent_pos": state[k]}
        batch = _policy_batch(bundle, obs, meta["instruction"])
        with torch.inference_mode():
            bundle.policy.predict_action_chunk(batch)
    records, recorder.records = recorder.records, []
    return {key: np.stack([r[key] for r in records]) for key in ("vlm", "embed", "expert", "chunk")}


def keep_vlm_layers(arrays: dict, meta: dict, layers) -> tuple[dict, dict]:
    """Zero every VLM layer not in `layers`; record the kept ones in meta["kept_vlm_layers"]."""
    vlm = arrays["vlm"].copy()
    keep = sorted(set(int(x) for x in layers))
    if not keep or min(keep) < 0 or max(keep) >= vlm.shape[1]:
        raise ValueError(f"--keep-layers must be in 0..{vlm.shape[1] - 1}, got {layers}")
    vlm[:, [i for i in range(vlm.shape[1]) if i not in keep]] = 0
    return {**arrays, "vlm": vlm}, {**meta, "kept_vlm_layers": keep}


def save_rollout(out_dir: Path, meta: dict, arrays: dict) -> None:
    """Write npz then json, each via a temporary file, so a present json means a complete rollout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = meta["rollout_id"]
    _write_npz(out_dir, rid, {"meta": np.array(json.dumps(meta)), **arrays})
    tmp_json = out_dir / f".{rid}.tmp.json"
    tmp_json.write_text(json.dumps(meta, indent=1))
    os.replace(tmp_json, out_dir / f"{rid}.json")


def _write_npz(out_dir: Path, rid: str, arrays: dict) -> None:
    """Write `<rid>.npz` compressed, via a temporary file and an atomic replace."""
    tmp = out_dir / f".{rid}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_dir / f"{rid}.npz")


# Re-extracted activations match stored ones within float16 rounding: float16 has a 2**-11
# relative step, and GPU arithmetic accumulates a few steps (tests/test_rollout_gpu.py).
REEXTRACT_RTOL = 4 * 2**-11
REEXTRACT_ATOL = 1e-3

# (meta, images, state) -> re-extracted activations, including `vlm` and `embed`.
Extractor = Callable[[dict, np.ndarray, np.ndarray], dict[str, np.ndarray]]


def policy_extractor(bundle: PolicyBundle, recorder: ActivationRecorder) -> Extractor:
    """The real extractor for `backfill_embed`: `reextract_activations` with a loaded policy."""
    return partial(reextract_activations, bundle, recorder)


def reextraction_deviation(got: np.ndarray, stored: np.ndarray) -> float:
    """Largest |got - stored| in units of the re-extraction tolerance; at most 1 means a match.

    An element's tolerance is `REEXTRACT_ATOL + REEXTRACT_RTOL * |stored|`, as in
    `np.testing.assert_allclose`. A shape mismatch is infinitely far.
    """
    if got.shape != stored.shape:
        return float("inf")
    a, b = got.astype(np.float32), stored.astype(np.float32)
    return float(np.max(np.abs(a - b) / (REEXTRACT_ATOL + REEXTRACT_RTOL * np.abs(b)), initial=0.0))


@dataclass
class BackfillResult:
    filled: int = 0
    skipped: int = 0  # already held `embed`
    rejected: dict[str, float] = field(default_factory=dict)  # rollout id -> vlm deviation
    max_deviation: float = 0.0  # largest vlm deviation over the records checked (filled and rejected)


def backfill_embed(records_dir: Path, rollout_ids: Iterable[str], extract: Extractor) -> BackfillResult:
    """Add `embed` to the records `rollout_ids` in `records_dir` that lack it.

    Each record's saved inputs go through `extract` (see `policy_extractor`). The record is
    rewritten only if the re-extracted `vlm` matches the stored one (`reextraction_deviation`
    at most 1): its `.npz` is replaced atomically by one holding every existing array and the
    embedded metadata unchanged, plus `embed`, in `save_rollout`'s compressed format. The
    summary `.json` is never touched. A record that fails the check is left as it was and
    logged with its deviation. A record that already holds `embed` is skipped without
    calling `extract`, so a stopped backfill resumes where it left off.
    """
    records_dir = Path(records_dir)
    result = BackfillResult()
    for rid in rollout_ids:
        path = records_dir / f"{rid}.npz"
        with np.load(path) as z:
            if "embed" in z.files:
                result.skipped += 1
                continue
            arrays = {k: z[k] for k in z.files}
        got = extract(json.loads(str(arrays["meta"])), arrays["images"], arrays["state"])
        deviation = reextraction_deviation(got["vlm"], arrays["vlm"])
        result.max_deviation = max(result.max_deviation, deviation)
        if not deviation <= 1:
            result.rejected[rid] = deviation
            log.warning("backfill rejected %s: vlm deviation %.3g x tolerance", rid, deviation)
            continue
        _write_npz(records_dir, rid, {**arrays, "embed": got["embed"]})
        result.filled += 1
        log.info("backfilled %s (vlm deviation %.3g x tolerance)", rid, deviation)
    return result
