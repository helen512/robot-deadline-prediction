"""LIBERO environment with explicit scene control.

`ProbeEnv.reset_scene` replaces lerobot's `LiberoEnv.reset`: it loads one stock
initial state by index, optionally moves the target object, then runs the same
no-op settle steps lerobot runs.
"""

from __future__ import annotations

import numpy as np
from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv, _get_suite, get_libero_dummy_action

from .scene import (TARGET_RECT, jitter_object_xy, object_pose, perturbed_object, place_object, place_target,
                    sample_target_xy, SETTLE_LIMIT)

# Matches lerobot-eval's LIBERO config (lerobot/envs/configs.py), which the policy was evaluated with.
OBSERVATION_SIZE = 360
CONTROL_FREQ = 20
MAX_SETTLE_ATTEMPTS = 20  # jittered placements tried before a scene is given up


class ProbeEnv(LiberoEnv):
    def __init__(self, suite_name: str, task_id: int):
        super().__init__(
            task_suite=_get_suite(suite_name),
            task_id=task_id,
            task_suite_name=suite_name,
            obs_type="pixels_agent_pos",
            observation_width=OBSERVATION_SIZE,
            observation_height=OBSERVATION_SIZE,
            control_freq=CONTROL_FREQ,
            init_states=True,
            hard_reset=True,
        )
        self.suite_name = suite_name
        self.task_id = task_id
        self.max_steps = TASK_SUITE_MAX_STEPS[suite_name]

    @property
    def inner(self):
        """The LIBERO problem env (holds the MuJoCo sim)."""
        return self._env.env

    @property
    def n_init_states(self) -> int:
        return len(self._init_states)

    def object_names(self) -> list[str]:
        return list(self.inner.objects_dict.keys())

    def object_poses(self) -> np.ndarray:
        """(n_objects, 7) world position and wxyz quaternion, in `object_names()` order."""
        return np.stack([object_pose(self.inner, n) for n in self.object_names()])

    def _settle(self, init_state_id: int):
        """Run the no-op settle steps; returns the last raw observation and the scene description."""
        scene = {"init_state_id": int(init_state_id)}
        before = self.object_poses()
        raw_obs = None
        for _ in range(self.num_steps_wait):
            raw_obs, _, _, _ = self._env.step(get_libero_dummy_action())
        after = self.object_poses()
        # How far each object slid while settling; a large value means a bad placement. Vertical
        # drops of a few centimetres are normal: stock initial states hold objects above the floor.
        scene["settle_shift_xy_m"] = np.linalg.norm(after[:, :2] - before[:, :2], axis=1).tolist()
        scene["settle_drop_z_m"] = (before[:, 2] - after[:, 2]).tolist()
        return raw_obs, scene

    def reset_scene(
        self,
        init_state_id: int,
        rng: np.random.Generator | None = None,
        rect: tuple[float, float, float, float] = TARGET_RECT,
        jitter_radius: float | None = None,
    ):
        """Load stock initial state `init_state_id`; if `rng` is given, move one object first: with
        `jitter_radius`, `perturbed_object` within that distance of its stock place (other suites);
        otherwise the target, inside `rect` (libero_object).

        Returns the observation after the settle steps and a dict describing the scene.
        """
        self._ensure_env()
        if rng is not None and jitter_radius is not None:
            name = perturbed_object(self.inner, self.suite_name, self.task_id)
            if name is None:
                raise ValueError(f"{self.suite_name} task {self.task_id} has no movable object to jitter")
            for attempt in range(1, MAX_SETTLE_ATTEMPTS + 1):
                self._env.reset()
                self._env.set_init_state(self._init_states[init_state_id])
                stock_xy = object_pose(self.inner, name)[:2].tolist()
                xy, tries = jitter_object_xy(self.inner, rng, name, jitter_radius)
                place_object(self.inner, name, xy)
                raw_obs, scene = self._settle(init_state_id)
                if scene["settle_shift_xy_m"][self.object_names().index(name)] <= SETTLE_LIMIT:
                    break
            else:
                raise RuntimeError(f"{name} slid more than {SETTLE_LIMIT} m in {MAX_SETTLE_ATTEMPTS} placements")
            scene.update(perturbed=True, moved_object=name, jitter_radius=float(jitter_radius), stock_xy=stock_xy,
                         sampled_xy=xy.tolist(), sample_tries=tries, settle_attempts=attempt)
        else:
            self._env.reset()
            self._env.set_init_state(self._init_states[init_state_id])
            placed = {}
            if rng is not None:
                xy, tries = sample_target_xy(self.inner, rng, rect)
                place_target(self.inner, xy)
                placed = {"target_rect": list(rect), "sampled_target_xy": xy.tolist(), "sample_tries": tries}
            raw_obs, scene = self._settle(init_state_id)
            scene.update(perturbed=rng is not None, **placed)

        for robot in self._env.robots:
            robot.controller.use_delta = True  # lerobot's "relative" control mode
        return self._format_raw_obs(raw_obs), scene
