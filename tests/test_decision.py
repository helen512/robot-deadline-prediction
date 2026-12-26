"""Abort-and-retry replay (decision.py) and the failure-type classifier (failure_modes.py) on hand-built cases."""

from __future__ import annotations

import numpy as np

from time_probe.analysis.decision import GRID, Attempt, Scene, evaluate_tier, run_scene
from time_probe.analysis.failure_modes import classify

T = np.arange(0, 280, 10, dtype=float)


def attempt(tau: float, p: float, p0: float = 0.9) -> Attempt:
    """An attempt whose estimator says P(success within x) = p0 at t = 0 and p at every later step, for x > 0."""
    cdf = np.where(GRID[None] > 0, p, 0.0).repeat(len(T), 0)
    cdf[0] = np.where(GRID > 0, p0, 0.0)
    steps = T[T < tau] if np.isfinite(tau) else T
    return Attempt(t=steps, cdf={k: cdf[: len(steps)] for k in ("two-part", "hazard", "success-only")}, tau=tau)


def test_never_abort_runs_one_failure_to_the_limit():
    sc = Scene(task=0, tier="tier1", attempts=[attempt(np.inf, 0.1), attempt(120, 0.9)])
    assert run_scene(sc, [0, 1], 280, 20, "never", None) == (False, 280.0, 0, 0)
    assert run_scene(sc, [0, 1], 420, 20, "never", None) == (True, 280 + 20 + 120, 0, 0)


def test_threshold_aborts_a_doomed_attempt_and_the_retry_succeeds():
    sc = Scene(task=0, tier="tier1", attempts=[attempt(np.inf, 0.1), attempt(120, 0.9)])
    done, used, aborts, false_aborts = run_scene(sc, [0, 1], 280, 20, "two-part", 0.5)
    assert (done, used, aborts, false_aborts) == (True, 10 + 20 + 120, 1, 0)


def test_no_abort_without_budget_for_a_retry():
    """With the reset eating the whole remaining budget a fresh attempt has probability 0: never abort."""
    sc = Scene(task=0, tier="tier1", attempts=[attempt(np.inf, 0.0), attempt(120, 0.9)])
    assert run_scene(sc, [0, 1], 280, 280, "two-part", 1.5)[2] == 0


def test_false_abort_is_counted_and_the_last_attempt_is_never_aborted():
    sc = Scene(task=0, tier="tier1", attempts=[attempt(150, 0.1), attempt(130, 0.1)])
    done, used, aborts, false_aborts = run_scene(sc, [0, 1], 280, 20, "two-part", 0.5)
    assert (done, aborts, false_aborts) == (True, 1, 1) and used == 10 + 20 + 130


def test_oracle_and_timeout():
    sc = Scene(task=0, tier="tier1", attempts=[attempt(np.inf, 0.5), attempt(100, 0.5)])
    assert run_scene(sc, [0, 1], 280, 20, "oracle", None)[:2] == (True, 130.0)
    assert run_scene(sc, [0, 1], 280, 20, "timeout", 60)[:2] == (True, 60 + 20 + 100)


def test_evaluate_tier_prefers_the_estimator_when_it_is_informative():
    scenes = [Scene(task=k % 3, tier="tier1", attempts=[attempt(np.inf, 0.05), attempt(110, 0.95),
                                                         attempt(np.inf, 0.05)]) for k in range(9)]
    res = evaluate_tier(scenes, 280, 20)
    assert res["two-part"]["completed"] >= res["never"]["completed"]
    assert res["oracle"]["completed"] >= res["two-part"]["completed"] - 1e-9


def _pose(target_rise, other_rise, target_end):
    pose = np.zeros((11, 3, 7))
    pose[:, :, 2] = 0.9
    pose[5, 0, 2] += target_rise
    pose[5, 1, 2] += other_rise
    pose[-1, 0, 2] += target_end
    return pose


META = {"success": False, "object_names": ["soup_1", "milk_1", "basket_1"], "target_object": "soup_1"}


def test_failure_types():
    assert classify({**META, "success": True}, _pose(0.2, 0, 0.07)) == "success"
    assert classify(META, _pose(0.0, 0.2, 0.0)) == "wrong_object"
    assert classify(META, _pose(0.01, 0.0, 0.0)) == "no_grasp"
    assert classify(META, _pose(0.2, 0.0, 0.14)) == "not_released"
    assert classify(META, _pose(0.2, 0.0, 0.02)) == "placed_outside"
