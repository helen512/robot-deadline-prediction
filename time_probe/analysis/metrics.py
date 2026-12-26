"""Metrics, confidence intervals by resampling scenes, the noise floor and the success claim
(plan: Evaluation). Tier-agnostic: everything here takes the scored inference steps (`Steps`) or
rollouts, whatever split they come from.

Confidence intervals are percentile intervals over bootstrap replicates that draw scenes with
replacement within each task, so every replicate keeps the task mix. A scene drawn twice counts
as two scenes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..manifest import HORIZON
from .dataset import Steps, scene_keys, task_keys

CONTROL_STEP_S = 0.05
N_BOOT = 2000
LEVEL = 0.95


def scene_resamples(scene: np.ndarray, stratum: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """Yield `(rows, copy)` per bootstrap replicate: the row indices of the drawn scenes, and for
    each row the index of the draw it belongs to (distinct for two draws of one scene)."""
    scene = np.asarray(scene)
    scenes, inverse = np.unique(scene, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(len(scenes)))
    sizes = np.bincount(inverse, minlength=len(scenes))
    stratum_of_scene = np.asarray(stratum)[order][starts]
    by_stratum = [np.flatnonzero(stratum_of_scene == s) for s in np.unique(stratum_of_scene)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        drawn = np.concatenate([rng.choice(ids, len(ids)) for ids in by_stratum])
        n = sizes[drawn]
        copy = np.repeat(np.arange(len(drawn)), n)
        offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        yield order[starts[drawn][copy] + offset], copy


def interval(samples, level: float = LEVEL) -> list[float]:
    a = (1 - level) / 2
    return [float(np.nanquantile(samples, a)), float(np.nanquantile(samples, 1 - a))]


def _noise_floor_stats(task_time: np.ndarray, scene: np.ndarray) -> tuple[float, float]:
    """Pooled within-scene SD (n - 1 per scene) and the MAE of predicting each rollout by its
    scene's true mean, estimated without the bias of using the sample mean."""
    _, inv, n = np.unique(scene, return_inverse=True, return_counts=True)
    mean = np.bincount(inv, task_time) / n
    dev = task_time - mean[inv]
    sd = np.sqrt((dev**2).sum() / (n - 1).sum())
    mae = np.mean(np.abs(dev) * np.sqrt(n / (n - 1))[inv])
    return float(sd), float(mae)


def noise_floor(
    rollouts: pd.DataFrame, split: str | None = None, n_boot: int = N_BOOT, seed: int = 0, level: float = LEVEL
) -> dict:
    """Spread of task time across noise seeds on one scene, from the successful rollouts at the main
    execution horizon of every scene (of `split`, if given) with at least two successful noise seeds.
    `mae_t0` is the lowest MAE a t = 0 predictor that sees only the scene can reach."""
    r = rollouts
    keep = (r["execution_horizon"] == HORIZON).to_numpy() & r["success"].to_numpy(bool)
    if split is not None:
        keep &= (r["split"] == split).to_numpy()
    r = r[keep]
    scene = scene_keys(r["suite"], r["task_id"], r["scene_id"])
    _, inv, counts = np.unique(scene, return_inverse=True, return_counts=True)
    repeated = counts[inv] >= 2
    r, scene = r[repeated], scene[repeated]
    if len(r) == 0:
        raise ValueError("no scene has two successful noise seeds")
    task_time = r["task_time"].to_numpy(float)
    stratum = task_keys(r["suite"], r["task_id"])

    sd, mae = _noise_floor_stats(task_time, scene)
    boot = np.array([_noise_floor_stats(task_time[rows], copy) for rows, copy in scene_resamples(scene, stratum, n_boot, seed)])
    return {
        "sd": sd,
        "sd_ci": interval(boot[:, 0], level),
        "mae_t0": {"value": mae, "ci": interval(boot[:, 1], level)},
        "mae_t0_s": {"value": mae * CONTROL_STEP_S, "ci": [v * CONTROL_STEP_S for v in interval(boot[:, 1], level)]},
        "n_scenes": int(len(np.unique(scene))),
        "n_rollouts": int(len(r)),
    }


def t0_prediction_ranges(steps: Steps, predictions: dict[str, np.ndarray]) -> dict[str, dict]:
    """Mean, min and max of each predictor's task-time prediction at t = 0 over the scored rollouts,
    and of the true task time ("true task time")."""
    t0 = steps.t == 0
    out = {}
    for name, v in {"true task time": steps.remaining, **predictions}.items():
        v = np.asarray(v, float)[t0]
        out[name] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    return out


def noise_floor_or_none(rollouts: pd.DataFrame, split: str | None = None, n_boot: int = N_BOOT, seed: int = 0,
                        level: float = LEVEL) -> dict | None:
    """`noise_floor`, or None when no scene has two successful noise seeds."""
    try:
        return noise_floor(rollouts, split, n_boot, seed, level)
    except ValueError:
        return None


def _within_task_r2(y: np.ndarray, pred: np.ndarray, task: np.ndarray) -> float:
    """1 - SSE / SST, with SST taken around each task's own mean: the share of the within-task
    variance explained. A predictor that knows only the task scores at most 0."""
    _, inv, n = np.unique(task, return_inverse=True, return_counts=True)
    task_mean = np.bincount(inv, y) / n
    sst = ((y - task_mean[inv]) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / sst) if sst > 0 else float("nan")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def point_metrics(steps: Steps, pred: np.ndarray) -> dict[str, float]:
    """Metrics of a point prediction of remaining control steps, one per row of `steps`.

    mae_t0          MAE at the first inference step of each rollout (t = 0), control steps
    mae_rollout     MAE over all inference steps of a rollout, averaged over rollouts (each counts once)
    *_s             the same in seconds
    r2_within_t0    within-task R^2 at t = 0
    spearman_t0     rank correlation of predicted and true task time at t = 0, over all rollouts
    """
    pred = np.asarray(pred, dtype=float)
    err = np.abs(pred - steps.remaining)
    t0 = steps.t == 0
    _, inv, n = np.unique(steps.rollout, return_inverse=True, return_counts=True)
    out = {
        "mae_t0": float(err[t0].mean()) if t0.any() else float("nan"),
        "mae_rollout": float(np.mean(np.bincount(inv, err) / n)),
        "r2_within_t0": _within_task_r2(steps.remaining[t0], pred[t0], steps.task_id[t0]),
        "spearman_t0": spearman(steps.remaining[t0], pred[t0]),
    }
    out["mae_t0_s"] = out["mae_t0"] * CONTROL_STEP_S
    out["mae_rollout_s"] = out["mae_rollout"] * CONTROL_STEP_S
    return out


def evaluate(
    steps: Steps,
    predictions: dict[str, np.ndarray],
    reference: str | None = "task_mean",
    metric_fn: Callable[[Steps, np.ndarray], dict[str, float]] = point_metrics,
    n_boot: int = N_BOOT,
    seed: int = 0,
    level: float = LEVEL,
    scene: np.ndarray | None = None,
    stratum: np.ndarray | None = None,
    pairs: list[tuple[str, str]] | None = None,
) -> dict:
    """Score each predictor's predictions on the scored `steps`, with confidence intervals by
    resampling scenes.

    `predictions` maps a predictor name to an array whose first axis lines up with the rows of
    `steps` (a point prediction, or e.g. quantiles for a distribution probe, as `metric_fn` expects).
    `metric_fn(steps, prediction)` returns a dict of named metrics. Scenes default to
    `steps.scene_groups` and strata to `steps.task_id`; pass both for data whose task ids are not
    unique (several suites). `difference` holds each predictor's metrics minus the reference's,
    with paired intervals (the same replicates for both). Each `(a, b)` of `pairs` adds `paired["a
    minus b"]`, a's metrics minus b's with paired intervals, from the same replicates.
    """
    if reference is not None and reference not in predictions:
        raise KeyError(f"reference predictor {reference!r} not among {sorted(predictions)}")
    scene = steps.scene_groups if scene is None else np.asarray(scene)
    stratum = steps.task_id if stratum is None else np.asarray(stratum)
    # Metrics never read the features; dropping them keeps each replicate cheap.
    light = Steps(**{**steps.__dict__, "X": np.zeros((len(steps), 0), np.float32), "geometry": None})
    preds = {k: np.asarray(v) for k, v in predictions.items()}

    point = {k: metric_fn(light, v) for k, v in preds.items()}
    boot = {k: {m: [] for m in point[k]} for k in preds}
    for rows, copy in scene_resamples(scene, stratum, n_boot, seed):
        rep = light.subset(rows)
        # A rollout drawn twice (its scene drawn twice) counts as two rollouts.
        rep.rollout = np.unique(np.stack([copy, rep.rollout]), axis=1, return_inverse=True)[1].ravel()
        for k, v in preds.items():
            for m, x in metric_fn(rep, v[rows]).items():
                boot[k][m].append(x)
    boot = {k: {m: np.asarray(x) for m, x in d.items()} for k, d in boot.items()}

    def summary(value, samples):
        return {"value": value, "ci": interval(samples, level)}

    out = {
        "n_steps": len(steps),
        "n_rollouts": int(len(np.unique(steps.rollout))),
        "n_scenes": int(len(np.unique(scene))),
        "n_boot": n_boot,
        "level": level,
        "reference": reference,
        "metrics": {k: {m: summary(v, boot[k][m]) for m, v in point[k].items()} for k in preds},
    }
    if reference is not None:
        ref_point, ref_boot = point[reference], boot[reference]
        out["difference"] = {
            k: {m: summary(v - ref_point[m], boot[k][m] - ref_boot[m]) for m, v in point[k].items() if m in ref_point}
            for k in preds
            if k != reference
        }
    if pairs:
        out["paired"] = {
            f"{a} minus {b}": {m: summary(v - point[b][m], boot[a][m] - boot[b][m]) for m, v in point[a].items()
                               if m in point[b]}
            for a, b in pairs
        }
    return out


def success_claim(evaluation: dict, probe: str = "point_probe", metric: str = "mae_t0",
                  reference: str | None = None) -> dict:
    """The plan's success claim: the probe's within-task error at t = 0 is below the reference
    (task-mean) baseline's, with a confidence interval on the difference that excludes zero.
    Within-task error is MAE at t = 0: the task-mean baseline knows the task, so the whole of its
    error is within-task, and the probe beats it only by explaining within-task variance.

    With `reference`, the same test against another predictor (the task median), from the paired
    difference `evaluate` computed for the pair (probe, reference)."""
    if reference is None:
        diff = evaluation["difference"][probe][metric]
    else:
        diff = evaluation["paired"][f"{probe} minus {reference}"][metric]
    passed = bool(diff["ci"][1] < 0)
    ref = reference or evaluation["reference"]
    lo, hi = diff["ci"]
    return {
        "pass": passed,
        "probe": probe,
        "reference": ref,
        "metric": metric,
        "probe_value": evaluation["metrics"][probe][metric]["value"],
        "reference_value": evaluation["metrics"][ref][metric]["value"],
        "difference": diff["value"],
        "ci": diff["ci"],
        "level": evaluation["level"],
        "statement": (
            f"{'PASS' if passed else 'FAIL'}: {probe} minus {ref} {metric} = {diff['value']:+.2f} control steps, "
            f"{evaluation['level']:.0%} CI [{lo:+.2f}, {hi:+.2f}] by resampling {evaluation['n_scenes']} scenes"
        ),
    }
