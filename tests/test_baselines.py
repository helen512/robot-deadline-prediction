"""Baselines and controls through the Predictor protocol (fit on training steps, predict on others)."""

import numpy as np
import pytest

from time_probe.analysis.dataset import Steps
from time_probe.analysis.probes import ElapsedTimeBaseline, GeometryBaseline


def _steps(task_id, task_time, t, rollout=None, X=None):
    task_id, task_time, t = (np.asarray(a, dtype=float) for a in (task_id, task_time, t))
    n = len(t)
    return Steps(
        X=np.zeros((n, 1), np.float32) if X is None else X,
        rollout=np.arange(n) if rollout is None else np.asarray(rollout),
        task_id=task_id.astype(int),
        scene_id=np.arange(n),
        t=t,
        task_time=task_time,
        remaining=task_time - t,
    )


def test_elapsed_time_baseline_is_task_mean_minus_elapsed_steps():
    # Task 0 trained on rollouts of 100 and 120 steps (mean 110), task 1 on one of 200 steps.
    # Rollout 0 has three inference steps; each rollout counts once in the mean.
    train = _steps([0, 0, 0, 0, 1], [100, 100, 100, 120, 200], [0, 10, 20, 0, 0], rollout=[0, 0, 0, 1, 2])
    test = _steps([0, 0, 1, 5], [90, 90, 210, 50], [0, 30, 40, 10])
    pred = ElapsedTimeBaseline().fit(train).predict(test)
    # Task 5 is not in training: the mean over training rollouts, (100 + 120 + 200) / 3 = 140.
    np.testing.assert_allclose(pred, [110, 80, 160, 130])


def _late_geometry_steps(task_times):
    """One task, one rollout per scene, an inference step every 10 control steps. The first
    geometry column holds the rollout's task time minus 150 at every step after t = 0 and 0 at
    t = 0; the other columns are 0. So only geometry after t = 0 says anything about task time."""
    rows = [(r, T, t) for r, T in enumerate(task_times) for t in range(0, int(T), 10)]
    rollout, T, t = (np.array(x, dtype=float) for x in zip(*rows))
    steps = _steps(np.zeros(len(t)), T, t, rollout=rollout.astype(int))
    steps.scene_id = rollout.astype(int)
    steps.geometry = np.zeros((len(t), 11))
    steps.geometry[:, 0] = np.where(t > 0, T - 150.0, 0.0)
    return steps


def test_geometry_baseline_fitted_at_t0_counts_down_from_the_start():
    rng = np.random.default_rng(0)
    train = _late_geometry_steps(150 + rng.integers(-40, 40, 60))
    test = _late_geometry_steps([120, 200])
    pred = GeometryBaseline(fit_on="t0").fit(train).predict(test)
    # The t = 0 geometry is the same for every scene: the task median (that of the training
    # rollouts), counting down.
    median = np.median(train.task_time[train.t == 0])
    np.testing.assert_allclose(pred, median - test.t, atol=0.5)


def test_geometry_baseline_fitted_on_all_steps_reads_the_geometry_at_each_step():
    rng = np.random.default_rng(0)
    train = _late_geometry_steps(150 + rng.integers(-40, 40, 60))
    test = _late_geometry_steps([120, 200])
    pred = GeometryBaseline(fit_on="all_steps").fit(train).predict(test)
    late = test.t > 0
    # After t = 0 the geometry gives the task time, so the prediction is the remaining time.
    np.testing.assert_allclose(pred[late], test.remaining[late], atol=1.0)
