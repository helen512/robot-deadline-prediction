"""Action-chunking experiment (plan: Action-chunking experiment; issue #10).

The same scenes (seen tasks, `manifest.CHUNK_SCENES`) and noise seed 0 are run at execution
horizons 5, 25 and 50 (the chunking rollouts) and 10 (the main dataset). Per horizon:

  success rate          over every rollout of the paired scenes
  task time             control steps, and seconds at 20 Hz, over the horizon's successful rollouts
  inference calls       per successful rollout
  deployment time       per successful rollout: control steps x 0.05 s + inference calls x latency
                        (`deployment_s`), latency measured with compilation on (scripts/latency.py)
  probe error           a point probe fitted on the fit split of the main dataset (horizon 10), scored
                        on the horizon's successful rollouts with `metrics.evaluate`, next to the
                        task-mean baseline fitted on the same rollouts

Scenes are paired: only scenes with a rollout at every horizon are used, and intervals come from
one set of bootstrap replicates that draws scenes with replacement within each task
(`metrics.scene_resamples`) and applies the same draw to every horizon. Differences from horizon 10
(and horizon 5 minus horizon 50, the ends of the curve) are taken per scene, over the scenes where
both horizons succeed, so a difference in task time is not a difference in which scenes succeed.

The first inference step of a scene sees the same observation at every horizon, so the probe's
prediction at t = 0 is the same at every horizon (the recorded activations are identical) and its error at t = 0
changes only through the task time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..manifest import CHUNK_HORIZONS, CHUNK_SCENES, HORIZON, OBJECT, SEEN_TASKS
from .dataset import DEFAULT_FEATURE, Dataset, Feature, Steps, describe_feature, load_dataset
from .metrics import CONTROL_STEP_S, LEVEL, N_BOOT, evaluate, interval, scene_resamples
from .probes import L1Probe, TaskMeanBaseline, TaskMedianBaseline
from .palette import GRID, MUTED, SERIES, SURFACE, TEXT, TEXT_2
from .render import ci_cell, feature_sentence, interval_sentence
from .splits import successful

HORIZONS = tuple(sorted((HORIZON, *CHUNK_HORIZONS)))
REFERENCE = HORIZON
ENDS = (min(CHUNK_HORIZONS), max(CHUNK_HORIZONS))
# Per-rollout values of a successful rollout that get a mean per horizon and paired differences.
# The probe's absolute error, in control steps: at t = 0, and averaged over the rollout's inference
# steps (their means over rollouts are metrics.point_metrics' mae_t0 and mae_rollout).
TIME_METRICS = ("task_time_s", "inference_calls", "deployment_s", "probe_mae_t0", "probe_mae_rollout")


def deployment_s(control_steps, inference_calls, latency_ms: float):
    """Control steps at 20 Hz plus inference calls times the measured latency, in seconds."""
    return np.asarray(control_steps) * CONTROL_STEP_S + np.asarray(inference_calls) * latency_ms / 1000.0


def experiment_rollouts(rollouts: pd.DataFrame, horizons=HORIZONS) -> np.ndarray:
    """Mask of the experiment's rollouts in a dataset: seen tasks, chunking scenes, noise seed 0."""
    r = rollouts
    return (
        (r["suite"] == OBJECT)
        & r["perturb"].astype(bool)
        & r["task_id"].isin(SEEN_TASKS)
        & r["scene_id"].isin(CHUNK_SCENES)
        & (r["noise_seed"] == 0)
        & r["execution_horizon"].isin(horizons)
    ).to_numpy()


def _per_rollout(ds: Dataset, mask: np.ndarray, steps: Steps, pred: np.ndarray, latency_ms: float) -> pd.DataFrame:
    """One row per selected rollout: success, task time, inference calls, deployment time and the
    probe's absolute error at t = 0 and averaged over the rollout (NaN for a failed rollout)."""
    rows = np.flatnonzero(mask)
    r = ds.rollouts.iloc[rows]
    calls = np.bincount(ds.step_rollout, minlength=len(ds.rollouts))[rows]
    task_time = r["task_time"].to_numpy(float)
    err = np.abs(pred - steps.remaining)
    per = pd.DataFrame({"rollout": steps.rollout, "err": err, "t0": steps.t == 0})
    err_rollout = per.groupby("rollout")["err"].mean()
    err_t0 = per[per["t0"]].groupby("rollout")["err"].mean()
    return pd.DataFrame(
        {
            "task_id": r["task_id"].to_numpy(),
            "scene_id": r["scene_id"].to_numpy(),
            "horizon": r["execution_horizon"].to_numpy(),
            "success": r["success"].to_numpy(bool),
            "task_time_s": task_time * CONTROL_STEP_S,
            "inference_calls": np.where(np.isfinite(task_time), calls, np.nan),
            "deployment_s": deployment_s(task_time, calls, latency_ms),
            "probe_mae_t0": err_t0.reindex(rows).to_numpy(),
            "probe_mae_rollout": err_rollout.reindex(rows).to_numpy(),
            "rollout_id": r["rollout_id"].to_numpy(),
        }
    )


def _summaries(success: np.ndarray, values: dict[str, np.ndarray], rows: np.ndarray, pairs) -> dict:
    """Per-horizon means and paired differences over the scenes `rows` (a bootstrap draw).
    `success` is (scenes, horizons); each of `values` is (scenes, horizons), NaN where failed."""
    s = success[rows]
    out = {("level", j, "success_rate"): s[:, j].mean() for j in range(s.shape[1])}
    for name, v in values.items():
        v = v[rows]
        for j in range(v.shape[1]):
            out[("level", j, name)] = np.nanmean(v[:, j]) if s[:, j].any() else np.nan
    for a, b in pairs:
        out[("diff", (a, b), "success_rate")] = s[:, a].mean() - s[:, b].mean()
        both = s[:, a] & s[:, b]
        for name, v in values.items():
            v = v[rows]
            out[("diff", (a, b), name)] = (v[both, a] - v[both, b]).mean() if both.any() else np.nan
    return out


def chunking_table(
    bulk: Path | Dataset,
    chunk: Path | Dataset,
    latency_ms: float,
    feature: Feature = DEFAULT_FEATURE,
    bulk_cache: Path | None = None,
    chunk_cache: Path | None = None,
    workers: int = 1,
    n_boot: int = N_BOOT,
    seed: int = 0,
    level: float = LEVEL,
) -> dict:
    """The per-horizon table. `bulk` is the main dataset (its fit split trains the probe, its
    horizon-10 rollouts of the chunking scenes are horizon 10); `chunk` holds the other horizons.
    Directories are loaded with `feature`, cached in `bulk_cache` / `chunk_cache`."""
    bulk = bulk if isinstance(bulk, Dataset) else load_dataset(bulk, (feature,), bulk_cache, workers)
    chunk = chunk if isinstance(chunk, Dataset) else load_dataset(chunk, (feature,), chunk_cache, workers)

    train = bulk.steps(successful(bulk.rollouts, "fit"), feature)
    probe = L1Probe().fit(train)
    task_mean, task_median = TaskMeanBaseline().fit(train), TaskMedianBaseline().fit(train)

    sources = [(bulk, experiment_rollouts(bulk.rollouts, (REFERENCE,)))]
    sources.append((chunk, experiment_rollouts(chunk.rollouts, CHUNK_HORIZONS)))
    frames, probe_eval = [], {}
    for ds, mask in sources:
        steps = ds.steps(mask, feature)
        frames.append(_per_rollout(ds, mask, steps, probe.predict(steps), latency_ms))
    per_rollout = pd.concat(frames, ignore_index=True)

    # Pair scenes: keep the scenes with a rollout at every horizon.
    counts = per_rollout.groupby(["task_id", "scene_id"])["horizon"].nunique()
    paired = counts[counts == len(HORIZONS)].index
    per_rollout = per_rollout.set_index(["task_id", "scene_id"]).loc[paired].reset_index()
    wide = per_rollout.pivot(index=["task_id", "scene_id"], columns="horizon").sort_index()
    task = wide.index.get_level_values("task_id").to_numpy()
    success = wide["success"][list(HORIZONS)].to_numpy(bool)
    values = {m: wide[m][list(HORIZONS)].to_numpy(float) for m in TIME_METRICS}

    # Probe metrics per horizon, on that horizon's successful rollouts of the paired scenes.
    paired_ids = set(per_rollout.loc[per_rollout["success"], "rollout_id"])
    for ds, mask in sources:
        for h in sorted(ds.rollouts.loc[mask, "execution_horizon"].unique()):
            m = mask & (ds.rollouts["execution_horizon"] == h).to_numpy() & ds.rollouts["rollout_id"].isin(paired_ids).to_numpy()
            steps = ds.steps(m, feature)
            if len(steps):
                preds = {"point_probe": probe.predict(steps), "task_mean": task_mean.predict(steps),
                         "task_median": task_median.predict(steps)}
                probe_eval[int(h)] = evaluate(steps, preds, reference="task_mean", n_boot=n_boot, seed=seed, level=level)

    j = {h: i for i, h in enumerate(HORIZONS)}
    pairs = [(j[h], j[REFERENCE]) for h in HORIZONS if h != REFERENCE] + [(j[ENDS[0]], j[ENDS[1]])]
    # Neighbouring horizons not compared through horizon 10, for the horizon-1 decision.
    pairs += [(i + 1, i) for i in range(len(HORIZONS) - 1) if not {(i, i + 1), (i + 1, i)} & set(pairs)]
    scenes = np.arange(len(task))
    point = _summaries(success, values, scenes, pairs)
    boot = {k: [] for k in point}
    for rows, _ in scene_resamples(scenes, task, n_boot, seed):
        for k, v in _summaries(success, values, rows, pairs).items():
            boot[k].append(v)

    def summary(key):
        return {"value": float(point[key]), "ci": interval(np.asarray(boot[key], float), level)}

    per_horizon = {}
    for h in HORIZONS:
        i = j[h]
        row = {
            "n_rollouts": int(len(task)),
            "n_success": int(success[:, i].sum()),
            "success_rate": summary(("level", i, "success_rate")),
            **{m: summary(("level", i, m)) for m in TIME_METRICS},
        }
        row["task_time_steps"] = {
            "value": row["task_time_s"]["value"] / CONTROL_STEP_S,
            "ci": [v / CONTROL_STEP_S for v in row["task_time_s"]["ci"]],
        }
        if h in probe_eval:
            row["probe"] = probe_eval[h]["metrics"]
            row["probe_minus_task_mean"] = probe_eval[h]["difference"]["point_probe"]
        per_horizon[str(h)] = row

    difference = {}
    for a, b in pairs:
        name = f"{HORIZONS[a]}-{HORIZONS[b]}"  # horizon a minus horizon b
        d = {
            "minus": HORIZONS[b],
            "n_paired_success": int((success[:, a] & success[:, b]).sum()),
            "success_rate": summary(("diff", (a, b), "success_rate")),
        }
        for m in TIME_METRICS:
            d[m] = summary(("diff", (a, b), m))
        difference[name] = d

    n_expected = len(SEEN_TASKS) * len(CHUNK_SCENES)
    return {
        "feature": describe_feature(feature),
        "latency_ms": latency_ms,
        "horizons": list(HORIZONS),
        "reference_horizon": REFERENCE,
        "n_scenes": int(len(task)),
        "n_scenes_expected": n_expected,
        "complete": bool(len(task) == n_expected),
        "per_horizon": per_horizon,
        "difference": difference,
        "fitted": {"ridge_alpha": probe.alpha},
        "n_fit_rollouts": int(len(np.unique(train.rollout))),
        "n_fit_steps": len(train),
        "n_boot": n_boot,
        "level": level,
    }


# What the horizon-1 criterion looks at: the policy's behaviour and the probe's error over the
# rollout. Inference calls, and with them deployment time, fall with the horizon by construction.
TREND_METRICS = ("success_rate", "task_time_s", "probe_mae_rollout")


def _paired(difference: dict, a: str, b: str, metric: str) -> dict:
    """Horizon a minus horizon b, from whichever order the result stores."""
    if f"{a}-{b}" in difference:
        return difference[f"{a}-{b}"][metric]
    d = difference[f"{b}-{a}"][metric]
    return {"value": -d["value"], "ci": [-d["ci"][1], -d["ci"][0]]}


def horizon1_criterion(result: dict) -> dict:
    """The plan's rule, "add horizon 1 only if the curve from 5 to 50 shows a clear trend", made
    concrete with the paired intervals: a measure shows a clear trend when the horizon-5-minus-
    horizon-50 interval excludes zero (that sets the direction) and no step between neighbouring
    horizons clearly goes the other way (its interval lies wholly on the opposite side of zero).
    Steps within noise do not break a trend, so two neighbouring horizons may tie. The criterion is
    met if any of TREND_METRICS shows a clear trend. It is the plan's precondition ("only if"), not
    the decision: the per-step evidence it returns says where along 5-50 the trend lies."""
    horizons = [str(h) for h in result["horizons"]]
    diff = result["difference"]
    metrics = {}
    for m in TREND_METRICS:
        values = [result["per_horizon"][h][m]["value"] for h in horizons]
        ends = _paired(diff, horizons[0], horizons[-1], m)
        lo, hi = ends["ci"]
        excludes_zero = bool(lo > 0 or hi < 0)
        # Sign of (larger horizon minus smaller) along the trend: 5 minus 50 > 0 means decreasing.
        sign = -1 if lo > 0 else 1 if hi < 0 else 0
        steps = {f"{b}-{a}": _paired(diff, b, a, m) for a, b in zip(horizons, horizons[1:])}
        reversed_steps = [k for k, s in steps.items() if sign and (s["ci"][0] > 0 if sign < 0 else s["ci"][1] < 0)]
        metrics[m] = {
            "values": values,
            "direction": {-1: "decreasing", 1: "increasing", 0: None}[sign],
            "ends_difference": ends,
            "ends_excludes_zero": excludes_zero,
            "steps": steps,
            "reversed_steps": reversed_steps,
            "clear": bool(excludes_zero and not reversed_steps),
        }
    clear = [m for m, v in metrics.items() if v["clear"]]
    return {
        "criterion_met": bool(clear),
        "rule": f"a clear trend is a paired horizon {horizons[0]} minus horizon {horizons[-1]} interval that "
        "excludes zero, with no step between neighbouring horizons whose paired interval lies wholly in the "
        f"opposite direction, in any of {', '.join(TREND_METRICS)}",
        "metrics": metrics,
        "statement": (
            f"criterion met (horizon 1 may be added): clear trend from horizon {horizons[0]} to {horizons[-1]} "
            f"in {', '.join(clear)}."
            if clear
            else f"criterion not met (do not add horizon 1): no clear trend from horizon {horizons[0]} to "
            f"{horizons[-1]} in {', '.join(TREND_METRICS)}."
        ),
    }


def render_chunking(result: dict, decision: dict | None = None) -> str:
    """The per-horizon table, the paired differences and the horizon-1 decision, as Markdown."""
    ref = result["reference_horizon"]
    lines = [
        "# Action-chunking experiment",
        "",
        f"{result['n_scenes']} scenes paired across horizons {', '.join(map(str, result['horizons']))} "
        f"(of {result['n_scenes_expected']} expected{'' if result['complete'] else '; INCOMPLETE'}): seen tasks, "
        f"scenes {CHUNK_SCENES.start}-{CHUNK_SCENES.stop - 1}, noise seed 0. Horizon {ref} is the main dataset. "
        f"Deployment time = control steps x {CONTROL_STEP_S:g} s + inference calls x {result['latency_ms']:.1f} ms "
        "(median latency, compilation on, no hooks). Times, calls and probe errors are means over each horizon's "
        f"successful rollouts. Probe: fitted on {result['n_fit_rollouts']} successful fit-split rollouts at horizon "
        f"{ref} (penalty {result['fitted']['ridge_alpha']:g}); task mean and median fitted on the same rollouts. "
        f"{feature_sentence(result['feature'])} {interval_sentence(result['level'], result['n_boot'])}",
        "",
        "| horizon | rollouts | success rate | task time (s) | inference calls | deployment time (s) | "
        "probe MAE t=0 (steps) | probe MAE over rollout (steps) | task-mean MAE t=0 (steps) | "
        "task-median MAE t=0 (steps) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for h in map(str, result["horizons"]):
        r = result["per_horizon"][h]
        probe = r.get("probe", {})
        pp, tm, tmed = (probe.get(k, {}) for k in ("point_probe", "task_mean", "task_median"))
        lines.append(
            f"| {h} | {r['n_success']}/{r['n_rollouts']} | {ci_cell(r['success_rate'], '.2f')} | "
            f"{ci_cell(r['task_time_s'], '.2f')} | {ci_cell(r['inference_calls'], '.1f')} | {ci_cell(r['deployment_s'], '.2f')} | "
            f"{ci_cell(pp.get('mae_t0'), '.1f')} | {ci_cell(pp.get('mae_rollout'), '.1f')} | {ci_cell(tm.get('mae_t0'), '.1f')} | "
            f"{ci_cell(tmed.get('mae_t0'), '.1f')} |"
        )
    lines += [
        "",
        f"Paired differences (scenes where both horizons succeed; success rate over all paired scenes):",
        "",
        "| difference | paired successes | success rate | task time (s) | inference calls | deployment time (s) | "
        "probe MAE t=0 (steps) | probe MAE over rollout (steps) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, d in result["difference"].items():
        a = name.split("-")[0]
        lines.append(
            f"| {a} minus {d['minus']} | {d['n_paired_success']} | {ci_cell(d['success_rate'], '+.2f')} | "
            f"{ci_cell(d['task_time_s'], '+.2f')} | {ci_cell(d['inference_calls'], '+.1f')} | "
            f"{ci_cell(d['deployment_s'], '+.2f')} | {ci_cell(d['probe_mae_t0'], '+.1f')} | "
            f"{ci_cell(d['probe_mae_rollout'], '+.1f')} |"
        )
    if decision is not None:
        lines += ["", f"**Horizon 1 {decision['statement']}**", "", f"Rule: {decision['rule']}.", ""]
        for m, v in decision["metrics"].items():
            vals = ", ".join(f"{x:.3g}" for x in v["values"])
            steps = "; ".join(f"{k.replace('-', ' minus ')} {ci_cell(s, '+.3g')}" for k, s in v["steps"].items())
            verdict = "clear trend" if v["clear"] else (
                "steps clearly reversed: " + ", ".join(v["reversed_steps"]) if v["reversed_steps"]
                else "5 minus 50 interval includes 0")
            lines.append(
                f"- {m} at horizons {', '.join(map(str, result['horizons']))}: {vals}. "
                f"Horizon 5 minus 50 {ci_cell(v['ends_difference'], '+.3g')} ({v['direction'] or 'no direction'}); "
                f"neighbouring steps: {steps}. **{verdict}**"
            )
    lines.append("")
    return "\n".join(lines)


def plot_chunking(result: dict, path: Path) -> None:
    """Top row: each measure per execution horizon (log scale). Bottom row: the paired difference
    from horizon 10 (scenes where both succeed). Bars are the scene-resampling intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = result["horizons"]
    ref = result["reference_horizon"]
    per = {h: result["per_horizon"][str(h)] for h in hs}
    zero = {"value": 0.0, "ci": [0.0, 0.0]}

    def level(m):
        return lambda h: per[h][m]

    def diff(m):
        return lambda h: zero if h == ref else result["difference"][f"{h}-{ref}"][m]

    def probe(predictor, metric):
        return lambda h: per[h]["probe"][predictor][metric]

    columns = [
        ("Success rate", [("", level("success_rate"))], [("", diff("success_rate"))]),
        ("Task time (s)", [("", level("task_time_s"))], [("", diff("task_time_s"))]),
        ("Inference calls", [("", level("inference_calls"))], [("", diff("inference_calls"))]),
        (f"Deployment time (s), latency {result['latency_ms']:.0f} ms", [("", level("deployment_s"))],
         [("", diff("deployment_s"))]),
        (
            "Remaining-time MAE (steps)",
            [("probe, t = 0", probe("point_probe", "mae_t0")), ("probe, over rollout", probe("point_probe", "mae_rollout")),
             ("task mean, t = 0", probe("task_mean", "mae_t0"))],
            [("probe, t = 0", diff("probe_mae_t0")), ("probe, over rollout", diff("probe_mae_rollout"))],
        ),
    ]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT})
    fig, axes = plt.subplots(2, len(columns), figsize=(3.3 * len(columns), 6.4), facecolor=SURFACE)
    for c, (title, top, bottom) in enumerate(columns):
        for r, lines in enumerate((top, bottom)):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            if r == 1:
                ax.axhline(0, color=MUTED, lw=1)
            for k, (label, get) in enumerate(lines):
                v = np.array([get(h)["value"] for h in hs], float)
                ci = np.array([get(h)["ci"] for h in hs], float)
                x = np.array(hs) * (1 + 0.05 * (k - (len(lines) - 1) / 2))  # dodge overlapping bars
                ax.errorbar(x, v, yerr=np.abs(ci.T - v), color=SERIES[k], lw=2, marker="o", ms=5, capsize=0,
                            elinewidth=1.5, label=label or None, markeredgecolor=SURFACE, markeredgewidth=1)
            ax.set_xscale("log")
            ax.set_xticks(hs, [str(h) for h in hs])
            ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(title, loc="left", fontsize=10, color=TEXT)
            else:
                ax.set_title(f"minus horizon {ref}, paired", loc="left", fontsize=9, color=TEXT_2)
                ax.set_xlabel("execution horizon")
    # One legend for the MAE column (same colour per predictor in both rows), under its bottom panel.
    handles, labels = axes[0, -1].get_legend_handles_labels()
    axes[1, -1].legend(handles, labels, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper center",
                       bbox_to_anchor=(0.5, -0.22), ncol=1)
    fig.suptitle(
        f"Execution horizon: {result['n_scenes']} scenes paired across horizons, seen tasks. Means over each "
        f"horizon's successful rollouts; bars are {result['level']:.0%} scene-resampling intervals.",
        x=0.01, ha="left", fontsize=10, color=TEXT_2,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

