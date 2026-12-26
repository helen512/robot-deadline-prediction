"""Task-time spread on the bulk data: across scenes within a task, across noise seeds on one scene,
and their ratio, the bulk counterpart of the pilot's spread criterion (plan: Pilot; results report,
measured deviations). Reads the rollout metadata only (`dataset.read_rollouts`).

- Within-task spread: SD of task time over the successful main-dataset rollouts of each seen task
  (every seen split), pooled over tasks (squared deviations from each task's mean over n - tasks).
- Noise-seed spread: `metrics.noise_floor` on the tier-1 seed scenes, pooled and per seen task.
- Spread ratio: within-task SD over noise-seed SD, pooled and per task. `pilot_formula` repeats it
  with the pilot's formulas (time_probe.pilot_report): within-task variances averaged over tasks,
  per-scene seed variances averaged over scenes.
- Task times of the successful main-dataset rollouts per split (per suite for tier 3), and the
  longest successful task time of each libero_object task over every main-horizon rollout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..manifest import HORIZON, OBJECT, SEEN_TASKS
from .dataset import task_keys
from .metrics import N_BOOT, noise_floor_or_none
from .splits import successful

SEEN_SPLITS = ("fit", "val", "tier1")
NOISE_SPLIT = "tier1"


def _pooled_within_sd(times: np.ndarray, group: np.ndarray) -> float:
    _, inv, n = np.unique(group, return_inverse=True, return_counts=True)
    mean = np.bincount(inv, times) / n
    return float(np.sqrt(((times - mean[inv]) ** 2).sum() / (len(times) - len(n))))


def _range(times: np.ndarray) -> dict:
    return {"n_rollouts": int(len(times)), "mean": float(times.mean()), "min": float(times.min()),
            "max": float(times.max())}


def spread_summary(rollouts: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    r = rollouts
    seen = r[np.any([successful(r, s) for s in SEEN_SPLITS], axis=0)
             & (r["suite"] == OBJECT).to_numpy() & r["task_id"].isin(SEEN_TASKS).to_numpy()]
    times, task = seen["task_time"].to_numpy(float), seen["task_id"].to_numpy()
    within = _pooled_within_sd(times, task)
    noise = noise_floor_or_none(r, split=NOISE_SPLIT, n_boot=n_boot, seed=seed)

    per_task = {}
    for k in np.unique(task):
        t = times[task == k]
        floor = noise_floor_or_none(r[(r["suite"] == OBJECT) & (r["task_id"] == k)], split=NOISE_SPLIT,
                                    n_boot=n_boot, seed=seed)
        sd = float(np.std(t, ddof=1))
        per_task[str(int(k))] = {
            **_range(t), "sd": sd,
            "noise_sd": None if floor is None else floor["sd"],
            "n_noise_scenes": 0 if floor is None else floor["n_scenes"],
            "spread_ratio": None if floor is None else sd / floor["sd"],
        }

    # The pilot's formulas: variances averaged over tasks, and over seed scenes.
    main = r[(r["execution_horizon"] == HORIZON).to_numpy() & r["success"].to_numpy(bool)]
    seed_scenes = main[(main["split"] == NOISE_SPLIT).to_numpy()].groupby(["suite", "task_id", "scene_id"])["task_time"]
    seed_var = seed_scenes.var(ddof=1)[seed_scenes.count() >= 2]
    pilot_scene_sd = float(np.sqrt(np.mean([v["sd"] ** 2 for v in per_task.values()])))
    pilot_seed_sd = float(np.sqrt(seed_var.mean())) if len(seed_var) else float("nan")

    task_times = {}
    for split in (*SEEN_SPLITS, "tier2", "tier3"):
        m = successful(r, split)
        if split == "tier3":
            for suite in sorted(set(r.loc[m, "suite"])):
                task_times[suite] = _range(r.loc[m & (r["suite"] == suite).to_numpy(), "task_time"].to_numpy(float))
        elif m.any():
            task_times[split] = _range(r.loc[m, "task_time"].to_numpy(float))
    obj = main[main["suite"] == OBJECT]
    longest = obj.groupby(task_keys(obj["suite"], obj["task_id"]))["task_time"].max()

    return {
        "within_task_sd": within,
        "n_within_task_rollouts": int(len(times)),
        "noise_sd": None if noise is None else {"value": noise["sd"], "ci": noise["sd_ci"]},
        "n_noise_scenes": 0 if noise is None else noise["n_scenes"],
        "n_noise_rollouts": 0 if noise is None else noise["n_rollouts"],
        "spread_ratio": None if noise is None else within / noise["sd"],
        "pilot_formula": {"scene_sd": pilot_scene_sd, "seed_sd": pilot_seed_sd,
                          "spread_ratio": pilot_scene_sd / pilot_seed_sd},
        "per_task": per_task,
        "task_times": task_times,
        "longest_success": {k: float(v) for k, v in longest.items()},
    }


def _f(x, fmt=".1f") -> str:
    return "–" if x is None else f"{x:{fmt}}"


def render_spread(result: dict) -> str:
    noise = result["noise_sd"]
    pilot = result["pilot_formula"]
    lines = [
        "# Task-time spread: scenes against noise seeds",
        "",
        f"Within-task SD: {result['within_task_sd']:.1f} control steps, pooled over the seen tasks' "
        f"{result['n_within_task_rollouts']} successful main-dataset rollouts (fit, val and tier-1 scenes). "
        f"Noise-seed SD: {_f(noise and noise['value'])} [{_f(noise and noise['ci'][0])}, {_f(noise and noise['ci'][1])}] "
        f"(95% interval resampling scenes within task), within-scene, over {result['n_noise_rollouts']} successful "
        f"rollouts on {result['n_noise_scenes']} tier-1 scenes with at least two successful noise seeds. "
        f"**Spread ratio: {_f(result['spread_ratio'], '.2f')}** (the pilot's pass threshold is 2).",
        "",
        f"With the pilot's formulas (variances averaged over tasks, and over seed scenes): scene SD "
        f"{pilot['scene_sd']:.1f}, seed SD {pilot['seed_sd']:.1f}, ratio {pilot['spread_ratio']:.2f}.",
        "",
        "| seen task | rollouts | mean | min | max | SD | noise-seed SD | seed scenes | ratio |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in result["per_task"].items():
        lines.append(f"| {k} | {v['n_rollouts']} | {v['mean']:.1f} | {v['min']:.0f} | {v['max']:.0f} | {v['sd']:.1f} | "
                     f"{_f(v['noise_sd'])} | {v['n_noise_scenes']} | {_f(v['spread_ratio'], '.2f')} |")
    lines += ["", "Task times of the successful main-dataset rollouts (control steps):", "",
              "| set | rollouts | mean | min | max |", "|---|---|---|---|---|"]
    for k, v in result["task_times"].items():
        lines.append(f"| {k} | {v['n_rollouts']} | {v['mean']:.1f} | {v['min']:.0f} | {v['max']:.0f} |")
    lines += ["", "Longest successful task time per libero_object task, every noise seed: "
              + ", ".join(f"{k} {v:.0f}" for k, v in result["longest_success"].items()) + ".", ""]
    return "\n".join(lines)
