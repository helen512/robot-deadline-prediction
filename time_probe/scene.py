"""Scene perturbation: move one object of the task to a sampled floor position.

Only one object moves. Every other object keeps the position its stock initial state
gives it, and the moved object keeps its stock height and orientation. Positions are
world-frame metres; in libero_object the BDDL floor regions use the same x and y.

libero_object moves its target anywhere inside one shared rectangle (`sample_target_xy`).
The other suites (plandoc/2026-12-01-deadline-perturbed-suites-plan.md) move one object by
a random offset around its own stock position (`jitter_object_xy`), because their layouts
differ and some instructions name an object by where it is; `perturbed_object` says which.
"""

from __future__ import annotations

import zlib

import numpy as np

# Rectangles are x_min, x_max, y_min, y_max.
# FULL_RECT spans all six libero_object object slots; the first pilot (2026-11-14) used it and
# reached 58% success, because the policy rarely finds a target more than ~20 cm from its stock slot.
FULL_RECT = (-0.225, 0.175, -0.265, 0.085)
# TARGET_RECT is the shared smaller rectangle chosen after that pilot (2026-11-15). It contains
# both stock target slots, A (-0.12, -0.24) and B (0.05, -0.10), and every task samples from it.
TARGET_RECT = (-0.12, 0.10, -0.265, 0.0)

# Gap kept between the target's footprint and any other object's footprint.
CLEARANCE = 0.02

# Minimum distance between the target's centre and the basket's centre. The basket's
# listed horizontal radius (0.025 m) understates its real footprint.
BASKET_CLEARANCE = 0.12

SCENE_SEED_BASE = 20261114


def scene_rng(suite: str, task_id: int, scene_id: int) -> np.random.Generator:
    """The random generator that fixes one scene's sampled target position."""
    return np.random.default_rng([SCENE_SEED_BASE, zlib.crc32(suite.encode()), task_id, scene_id])


def target_name(inner) -> str:
    """The object the task asks the robot to move."""
    return inner.obj_of_interest[0]


def container_names(inner) -> list[str]:
    """Objects of interest other than the target (the basket in libero_object)."""
    return list(inner.obj_of_interest[1:])


def object_pose(inner, name: str) -> np.ndarray:
    """World position (3) and quaternion wxyz (4) of an object's body."""
    bid = inner.obj_body_id[name]
    return np.concatenate([inner.sim.data.body_xpos[bid], inner.sim.data.body_xquat[bid]])


def sample_target_xy(
    inner,
    rng: np.random.Generator,
    rect: tuple[float, float, float, float] = TARGET_RECT,
    max_tries: int = 10_000,
) -> tuple[np.ndarray, int]:
    """Sample a target x, y inside `rect` that clears every other object.

    Returns the position and the number of draws it took.
    """
    tgt = target_name(inner)
    containers = set(container_names(inner))
    r_t = inner.objects_dict[tgt].horizontal_radius
    others = [
        (name, object_pose(inner, name)[:2], obj.horizontal_radius)
        for name, obj in inner.objects_dict.items()
        if name != tgt
    ]
    for tries in range(1, max_tries + 1):
        xy = np.array([rng.uniform(rect[0], rect[1]), rng.uniform(rect[2], rect[3])])
        clear = all(
            np.linalg.norm(xy - oxy) >= (BASKET_CLEARANCE if name in containers else r_t + r_o + CLEARANCE)
            for name, oxy, r_o in others
        )
        if clear:
            return xy, tries
    raise RuntimeError(f"no clear target position found in {max_tries} draws")


# Tasks whose instruction would turn false or ambiguous if their object moved (task ids in each suite's
# own order): libero_spatial 0 and 8 name the bowl by its place relative to the plate ("between the
# plate and the ramekin", "next to the plate"); libero_goal 0 and 7 involve only fixtures (open the
# middle drawer, turn on the stove).
NOT_PERTURBED = {"libero_spatial": (0, 8), "libero_goal": (0, 7), "libero_10": ()}
# libero_10 task 4 says "the left plate" and "the right plate"; its first object of interest is a plate,
# so it moves the yellow and white mug instead.
MOVED_OBJECT_OVERRIDE = {("libero_10", 4): "white_yellow_mug_1"}
# A jittered placement is redrawn when the moved object slides more than this while settling (it was
# put on an edge or against furniture whose listed footprint is too small).
SETTLE_LIMIT = 0.02


def perturbed_object(inner, suite: str, task_id: int | None = None) -> str | None:
    """The object a jittered scene moves, or None when the task has no movable one.

    libero_spatial moves the plate (the second object of interest): the bowl to pick up is named by
    its position ("the bowl on the ramekin"), so moving it would make the instruction false. Other
    suites move the first object of interest, except where MOVED_OBJECT_OVERRIDE says otherwise.
    Tasks in NOT_PERTURBED, and fixtures and regions (a drawer, the stove), which are not in
    `objects_dict`, have nothing to move."""
    if task_id is not None and task_id in NOT_PERTURBED.get(suite, ()):
        return None
    ooi = list(inner.obj_of_interest)
    name = MOVED_OBJECT_OVERRIDE.get((suite, task_id))
    if name is None:
        name = ooi[1] if suite == "libero_spatial" and len(ooi) > 1 else ooi[0]
    return name if name in inner.objects_dict else None


def _footprints(inner, exclude: str) -> list[tuple[str, np.ndarray, float]]:
    """Name, x, y and horizontal radius of every object and fixture other than `exclude`."""
    out = []
    for table in (inner.objects_dict, getattr(inner, "fixtures_dict", {})):
        for name, obj in table.items():
            if name == exclude or name not in inner.obj_body_id:
                continue
            out.append((name, object_pose(inner, name)[:2], float(getattr(obj, "horizontal_radius", 0.0))))
    return out


def jitter_object_xy(
    inner,
    rng: np.random.Generator,
    name: str,
    radius: float,
    max_tries: int = 10_000,
) -> tuple[np.ndarray, int]:
    """Sample `name`'s stock x, y plus a uniform offset in a square of half-width `radius`.

    A sample is rejected if it brings the object closer to any other object or fixture than the usual
    clearance (`CLEARANCE` beyond both footprints), unless the stock scene already has them that
    close; then it must not be closer than in the stock scene. So a move never crowds the scene more
    than the stock layout does. Returns the position and the number of draws it took.
    """
    xy0 = object_pose(inner, name)[:2].copy()
    r_t = inner.objects_dict[name].horizontal_radius
    others = [(n, oxy, min(r_t + r_o + CLEARANCE, float(np.linalg.norm(xy0 - oxy))))
              for n, oxy, r_o in _footprints(inner, name)]
    for tries in range(1, max_tries + 1):
        xy = xy0 + rng.uniform(-radius, radius, size=2)
        if all(np.linalg.norm(xy - oxy) >= need for _, oxy, need in others):
            return xy, tries
    raise RuntimeError(f"no clear position for {name} within {radius} m in {max_tries} draws")


def place_object(inner, name: str, xy: np.ndarray) -> None:
    """Move an object's free joint to `xy`, keeping its height and orientation."""
    joint = inner.objects_dict[name].joints[-1]
    qpos = inner.sim.data.get_joint_qpos(joint).copy()
    qpos[:2] = xy
    inner.sim.data.set_joint_qpos(joint, qpos)
    inner.sim.data.set_joint_qvel(joint, np.zeros(6))
    inner.sim.forward()


def place_target(inner, xy: np.ndarray) -> None:
    """Move the target's free joint to `xy`, keeping its height and orientation."""
    place_object(inner, target_name(inner), xy)
