"""Split rules and job lists for every collection set in the plan ("Data collection").

Splits are fixed by scene number before anything runs, so a failed rollout never moves a
scene from one split to another; failures are dropped within their split at analysis time.

  seen tasks 0-6 (libero_object), 200 perturbed scenes each:
    scenes   0-127  fit
    scenes 128-159  val
    scenes 160-199  tier1
  unseen tasks 7-9 (libero_object), 100 perturbed scenes each:
    scenes   0-99   tier2
  noise seeds 1-4 on 20 scenes per libero_object task, never used for training:
    seen   scenes 160-179 (first 20 tier1 scenes)
    unseen scenes   0-19  (first 20 tier2 scenes)
  tier3: libero_spatial and libero_10, tasks 0-9, stock init states 0-19, noise seed 0
  chunking: seen tasks, scenes 160-189 (first 30 tier1 scenes), noise seed 0,
    execution horizons 5, 25, 50 (horizon 10 is the main dataset)

  deadline_pilot: libero_spatial, libero_goal and libero_10, 2 tasks each, perturbed scenes
    1000-1009, each object moved by up to 5 cm and up to 10 cm (PILOT_RADII) around its stock place,
    and libero_spatial and libero_10 also by up to 15 cm (deadline_pilot_15cm)
  perturbed_suites: every task of those suites that has an object to move (scene.NOT_PERTURBED leaves
    out libero_spatial 0, 8 and libero_goal 0, 7), scenes 1000-1039, at the radius the pilot chose
    (SUITE_RADIUS). Its rollout ids match the pilot's, so pilot rollouts at those radii count.
    (plandoc/2026-12-01-deadline-perturbed-suites-plan.md). Perturbed scenes of these suites are
    numbered from 1000 so they never share a number with a stock init state (0-49): scenes
    1000-1029 are suite_train, 1030-1039 suite_test.

All other jobs use execution horizon 10 and noise seed 0.
"""

from __future__ import annotations

from pathlib import Path

from .scene import NOT_PERTURBED, TARGET_RECT

OBJECT = "libero_object"
SEEN_TASKS = tuple(range(7))
UNSEEN_TASKS = (7, 8, 9)
N_SEEN_SCENES = 200
N_UNSEEN_SCENES = 100
SEEN_SPLITS = (("fit", 0, 128), ("val", 128, 160), ("tier1", 160, 200))
SEED_SCENES_SEEN = range(160, 180)
SEED_SCENES_UNSEEN = range(0, 20)
EXTRA_SEEDS = (1, 2, 3, 4)
TIER3_SUITES = ("libero_spatial", "libero_10")
TIER3_TASKS = tuple(range(10))
TIER3_INIT_STATES = range(20)
CHUNK_SCENES = range(160, 190)
CHUNK_HORIZONS = (5, 25, 50)
HORIZON = 10
N_INIT_STATES = 50  # every libero_object task has 50 stock init states

# multisuite (generalization across suites, analysis/deadline.py): more stock init states of other
# suites, written to their own folder (data/multisuite) so the tier-3 tables are unchanged. With
# tier3's init states 0-19, init states 0-19 of each suite are its test scenes and 20+ its training
# scenes. libero_goal is new, so it gets both.
MULTISUITE_INITS = {"libero_spatial": range(20, 50), "libero_goal": range(0, 40), "libero_10": range(20, 40)}

# deadline_pilot (perturbed scenes of other suites). scene.perturbed_object picks the object to move;
# scene.NOT_PERTURBED lists the tasks left out (task ids in each suite's own order).
PERTURBED_SCENE_BASE = 1000
N_SUITE_TRAIN, N_SUITE_TEST = 30, 10
PILOT_TASKS = {"libero_spatial": (1, 2), "libero_goal": (8, 9), "libero_10": (2, 4)}
PILOT_SCENES = range(PERTURBED_SCENE_BASE, PERTURBED_SCENE_BASE + 10)
PILOT_RADII = (0.05, 0.10)
# Second pilot round (the plan's rule): suites still above 85% success at 10 cm, tried at 15 cm.
PILOT_15CM_SUITES = ("libero_spatial", "libero_10")
# Radius per suite chosen by the pilot: success closest to 70% within 55-85% (2026-12-01:
# libero_spatial 85% at 15 cm, libero_goal 65% at 10 cm, libero_10 85% at 10 cm).
SUITE_RADIUS = {"libero_spatial": 0.15, "libero_goal": 0.10, "libero_10": 0.10}
SUITE_SCENES = range(PERTURBED_SCENE_BASE, PERTURBED_SCENE_BASE + N_SUITE_TRAIN + N_SUITE_TEST)

BULK_SETS = ("seen", "unseen", "seeds", "tier3")
ALL_SETS = BULK_SETS + ("chunking", "multisuite", "deadline_pilot", "deadline_pilot_15cm", "perturbed_suites")


def split_of(suite: str, task_id: int, scene_id: int, perturb: bool = True) -> str:
    """The split a scene belongs to, from its number alone."""
    if suite != OBJECT and perturb:
        return "suite_train" if scene_id < PERTURBED_SCENE_BASE + N_SUITE_TRAIN else "suite_test"
    if suite != OBJECT or not perturb:
        return "tier3"
    if task_id in UNSEEN_TASKS:
        return "tier2"
    for name, lo, hi in SEEN_SPLITS:
        if lo <= scene_id < hi:
            return name
    raise ValueError(f"scene {scene_id} is outside the {N_SEEN_SCENES} scenes of seen task {task_id}")


def _perturbed(set_name: str, task_id: int, scene_id: int, noise_seed: int, horizon: int = HORIZON) -> dict:
    return {
        "rollout_id": f"{OBJECT}_t{task_id}_s{scene_id:04d}_n{noise_seed}_h{horizon}",
        "suite": OBJECT,
        "task_id": task_id,
        "scene_id": scene_id,
        "init_state_id": scene_id % N_INIT_STATES,
        "perturb": True,
        "noise_seed": noise_seed,
        "execution_horizon": horizon,
        "target_rect": list(TARGET_RECT),
        "set": set_name,
        "split": split_of(OBJECT, task_id, scene_id),
    }


def _stock(suite: str, task_id: int, init_state_id: int) -> dict:
    return {
        "rollout_id": f"{suite}_t{task_id}_stock{init_state_id:02d}_n0_h{HORIZON}",
        "suite": suite,
        "task_id": task_id,
        "scene_id": init_state_id,
        "init_state_id": init_state_id,
        "perturb": False,
        "noise_seed": 0,
        "execution_horizon": HORIZON,
        "set": "tier3",
        "split": "tier3",
    }


def _jittered(set_name: str, suite: str, task_id: int, scene_id: int, radius: float) -> dict:
    return {
        "rollout_id": f"{suite}_t{task_id}_s{scene_id:04d}_j{round(radius * 100):02d}cm_n0_h{HORIZON}",
        "suite": suite,
        "task_id": task_id,
        "scene_id": scene_id,
        "init_state_id": scene_id % N_INIT_STATES,
        "perturb": True,
        "noise_seed": 0,
        "execution_horizon": HORIZON,
        "jitter_radius": radius,
        "set": set_name,
        "split": split_of(suite, task_id, scene_id),
    }


def jobs_for(set_name: str) -> list[dict]:
    if set_name == "seen":
        return [_perturbed("seen", t, s, 0) for t in SEEN_TASKS for s in range(N_SEEN_SCENES)]
    if set_name == "unseen":
        return [_perturbed("unseen", t, s, 0) for t in UNSEEN_TASKS for s in range(N_UNSEEN_SCENES)]
    if set_name == "seeds":
        return [
            _perturbed("seeds", t, s, n)
            for t in SEEN_TASKS + UNSEEN_TASKS
            for s in (SEED_SCENES_SEEN if t in SEEN_TASKS else SEED_SCENES_UNSEEN)
            for n in EXTRA_SEEDS
        ]
    if set_name == "tier3":
        return [_stock(su, t, i) for su in TIER3_SUITES for t in TIER3_TASKS for i in TIER3_INIT_STATES]
    if set_name == "multisuite":
        return [{**_stock(su, t, i), "set": "multisuite"} for su, inits in MULTISUITE_INITS.items()
                for t in TIER3_TASKS for i in inits]
    if set_name == "deadline_pilot":
        return [_jittered("deadline_pilot", su, t, s, r) for su, tasks in PILOT_TASKS.items() for t in tasks
                for r in PILOT_RADII for s in PILOT_SCENES]
    if set_name == "deadline_pilot_15cm":
        return [_jittered("deadline_pilot", su, t, s, 0.15) for su in PILOT_15CM_SUITES for t in PILOT_TASKS[su]
                for s in PILOT_SCENES]
    if set_name == "perturbed_suites":
        return [_jittered("perturbed_suites", su, t, s, r) for su, r in SUITE_RADIUS.items() for t in range(10)
                if t not in NOT_PERTURBED[su] for s in SUITE_SCENES]
    if set_name == "chunking":
        return [_perturbed("chunking", t, s, 0, h) for t in SEEN_TASKS for s in CHUNK_SCENES for h in CHUNK_HORIZONS]
    raise ValueError(f"unknown set {set_name!r}; known: {ALL_SETS}")


def pending_jobs(jobs: list, out_dir: Path, limit: int | None = None) -> list:
    """Jobs that still need running: those without `<out_dir>/<rollout_id>.json`.

    A present json means a complete rollout (save_rollout writes it last); a job that crashed
    has no json, so it runs again. The result is grouped by (suite, task_id), keeping the
    manifest order within a group, so one environment is reused per task; `limit` keeps the
    first `limit` of them. Jobs are any objects with rollout_id, suite and task_id attributes.
    """
    pending = [j for j in jobs if not (Path(out_dir) / f"{j.rollout_id}.json").exists()]
    pending.sort(key=lambda j: (j.suite, j.task_id))
    return pending if limit is None else pending[:limit]
