"""The data-needed curve (plan: Evaluation, Data needed): the point probe and the task-mean and
task-median baselines refitted on a given number of training scenes per task and scored on tier 1.

A training scene is a fit-split scene with a successful main-dataset rollout (only those are
fitted on, splits.successful); each has one such rollout. For each requested size, `n_draws` random
subsets of that many scenes per task are drawn, a probe is fitted on each, and the metrics are
averaged over the draws. The intervals resample tier-1 scenes (metrics.evaluate); the spread
over draws (training-subset noise) is reported separately.

A task with fewer training scenes than requested contributes all it has: the size is capped, and
the point says so (`capped`) and gives the scenes actually used per task. Nothing is resampled
or duplicated to reach a size. On the bulk data (fit split = scenes 0-127, ~62% success) the
seen tasks have 51-106 training scenes, so the 100 and 160 points are capped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import DEFAULT_FEATURE, Dataset, Feature, Steps, describe_feature, load_dataset
from .metrics import N_BOOT, evaluate, point_metrics
from .probes import L1Probe, TaskMeanBaseline, TaskMedianBaseline
from .palette import BASELINE, GRID, PROBE, SERIES, SURFACE, TEXT, TEXT_2
from .render import ci_cell, feature_sentence, interval_sentence
from .splits import successful

SIZES = (25, 50, 100, 160)
N_DRAWS = 5


def _draw_metrics(steps: Steps, preds: np.ndarray) -> dict[str, float]:
    """point_metrics of each draw's predictions (columns of `preds`), averaged over the draws."""
    per_draw = [point_metrics(steps, preds[:, d]) for d in range(preds.shape[1])]
    return {k: float(np.mean([m[k] for m in per_draw])) for k in per_draw[0]}


def available_scenes(ds: Dataset) -> dict[int, np.ndarray]:
    """Training scenes per seen task: scene ids with a successful main-dataset fit rollout."""
    r = ds.rollouts[successful(ds.rollouts, "fit")]
    return {int(k): np.sort(g["scene_id"].to_numpy()) for k, g in r.groupby("task_id")}


def data_curve(
    root: Path | Dataset,
    feature: Feature = DEFAULT_FEATURE,
    sizes=SIZES,
    n_draws: int = N_DRAWS,
    cache_dir: Path | None = None,
    workers: int = 1,
    make_probe=L1Probe,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict:
    ds = root if isinstance(root, Dataset) else load_dataset(root, (feature,), cache_dir, workers)
    r = ds.rollouts
    fit = successful(r, "fit")
    test = ds.steps(successful(r, "tier1"), feature)
    if not fit.any() or len(test) == 0:
        raise ValueError("need successful fit and tier-1 rollouts")
    available = available_scenes(ds)
    task, scene = r["task_id"].to_numpy(), r["scene_id"].to_numpy()

    points = []
    for size in sizes:
        capped = any(len(s) < size for s in available.values())
        # With every task capped all draws are the same subset; fit it once.
        draws = 1 if all(len(s) <= size for s in available.values()) else n_draws
        probe_preds, mean_preds, median_preds, n_steps = [], [], [], []
        for d in range(draws):
            rng = np.random.default_rng([seed, size, d])
            keep = np.zeros(len(r), bool)
            for k, scenes in available.items():
                chosen = rng.choice(scenes, min(size, len(scenes)), replace=False)
                keep |= fit & (task == k) & np.isin(scene, chosen)
            train = ds.steps(keep, feature)
            probe_preds.append(make_probe().fit(train).predict(test))
            mean_preds.append(TaskMeanBaseline().fit(train).predict(test))
            median_preds.append(TaskMedianBaseline().fit(train).predict(test))
            n_steps.append(len(train))
        preds = {"point_probe": np.stack(probe_preds, 1), "task_mean": np.stack(mean_preds, 1),
                 "task_median": np.stack(median_preds, 1)}
        ev = evaluate(test, preds, reference="task_mean", metric_fn=_draw_metrics, n_boot=n_boot, seed=seed)
        per_draw = [point_metrics(test, p)["mae_t0"] for p in probe_preds]
        used = {str(k): int(min(size, len(s))) for k, s in available.items()}
        points.append({
            "requested_scenes_per_task": int(size),
            "capped": bool(capped),
            "scenes_per_task": used,
            "mean_scenes_per_task": float(np.mean(list(used.values()))),
            "n_fit_rollouts": int(sum(used.values())),
            "n_fit_steps": int(np.mean(n_steps)),
            "n_draws": draws,
            "point_probe_mae_t0_per_draw": per_draw,
            "evaluation": ev,
        })
    return {
        "feature": describe_feature(feature),
        "sizes": [int(s) for s in sizes],
        "available_scenes_per_task": {str(k): int(len(s)) for k, s in available.items()},
        "n_tier1_rollouts": int(len(np.unique(test.rollout))),
        "points": points,
    }


def _capping_note(result: dict) -> str:
    avail = result["available_scenes_per_task"]
    capped = [p for p in result["points"] if p["capped"]]
    if not capped:
        return "No size exceeds the training scenes of any task."
    return (
        f"Training scenes available per task (successful fit-split rollouts): "
        + ", ".join(f"task {k}: {v}" for k, v in avail.items())
        + f". A size above a task's count uses all of that task's scenes (capped, never resampled); "
        + "capped sizes: " + ", ".join(
            f"{p['requested_scenes_per_task']} (actual {p['n_fit_rollouts']} scenes, "
            f"{min(p['scenes_per_task'].values())}-{max(p['scenes_per_task'].values())} per task)" for p in capped)
        + "."
    )


def render_curve(result: dict) -> str:
    cell = ci_cell
    ev0 = result["points"][0]["evaluation"]
    lines = [
        "# Data-needed curve",
        "",
        f"{feature_sentence(result['feature'])} Point probe and task-mean and task-median baselines refitted "
        f"on a random subset of training scenes per seen task (all inference steps of their successful fit-split "
        f"rollouts), scored on all {result['n_tier1_rollouts']} successful tier-1 rollouts. Each value is the mean over "
        f"draws of the training subset. {interval_sentence(ev0['level'], ev0['n_boot'])} Tier-1 scenes are "
        "resampled; the training-subset spread is the last column.",
        "",
        _capping_note(result),
        "",
        "| requested scenes/task | actual scenes/task (min-max) | fit rollouts | draws | probe MAE t=0 (steps) "
        "| task mean MAE t=0 | task median MAE t=0 | probe minus task mean | probe MAE over rollout | probe MAE t=0 range over draws |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in result["points"]:
        m, d = p["evaluation"]["metrics"], p["evaluation"]["difference"]["point_probe"]
        used = p["scenes_per_task"].values()
        draws = p["point_probe_mae_t0_per_draw"]
        lines.append(
            f"| {p['requested_scenes_per_task']}{' (capped)' if p['capped'] else ''} | {p['mean_scenes_per_task']:.1f} "
            f"({min(used)}-{max(used)}) | {p['n_fit_rollouts']} | {p['n_draws']} | {cell(m['point_probe']['mae_t0'])} "
            f"| {cell(m['task_mean']['mae_t0'])} | {cell(m['task_median']['mae_t0'])} | {cell(d['mae_t0'], '+.1f')} | {cell(m['point_probe']['mae_rollout'])} "
            f"| {min(draws):.1f}-{max(draws):.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def plot_curve(result: dict, path: Path) -> None:
    """Tier-1 MAE at t = 0 against the training scenes actually used per task (mean over tasks),
    probe and task-mean baseline, with the scene-resampling intervals. Capped sizes are hollow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = result["points"]
    x = np.array([p["mean_scenes_per_task"] for p in pts])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for name, label, color in (("point_probe", "point probe", PROBE), ("task_mean", "task-mean baseline", BASELINE),
                               ("task_median", "task-median baseline", SERIES[2])):
        v = np.array([p["evaluation"]["metrics"][name]["mae_t0"]["value"] for p in pts])
        ci = np.array([p["evaluation"]["metrics"][name]["mae_t0"]["ci"] for p in pts])
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=color, alpha=0.12, lw=0)
        ax.plot(x, v, color=color, lw=2, label=label, zorder=3)
        for xi, vi, p in zip(x, v, pts):
            ax.plot(xi, vi, "o", ms=8, mec=color, mew=2, mfc=SURFACE if p["capped"] else color, zorder=4)
        ax.annotate(label, (x[-1], v[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)
    # Requested sizes under their points; sizes capped to nearly the same count share one label.
    labels: list[tuple[float, list[dict]]] = []
    for xi, p in zip(x, pts):
        if labels and xi - labels[-1][0] < 0.05 * x.max():
            labels[-1][1].append(p)
        else:
            labels.append((xi, [p]))
    for xi, group in labels:
        tag = ", ".join(str(p["requested_scenes_per_task"]) for p in group)
        tag += " (capped)" if any(p["capped"] for p in group) else ""
        ax.annotate(tag, (xi, ax.get_ylim()[0]), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=TEXT_2, fontsize=8)
    ax.set_xlabel("training scenes per task actually used (mean over tasks; label = requested)", color=TEXT_2, fontsize=9)
    ax.set_ylabel("tier-1 MAE at t = 0 (control steps)", color=TEXT_2, fontsize=9)
    ax.set_title("Data-needed curve", color=TEXT, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.set_xlim(0, x.max() * 1.25)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=TEXT)
    fig.text(0.01, 0.01, "Bands: 95% intervals resampling tier-1 scenes. Hollow: size capped at the scenes available.",
             color=TEXT_2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
