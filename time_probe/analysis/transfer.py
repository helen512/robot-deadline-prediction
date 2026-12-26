"""Tiers 2 and 3: the predictors of the tier-1 table, fitted once on the fit split and scored with
no retraining on the unseen libero_object tasks (tier 2) and the stock scenes of libero_spatial
and libero_10 (tier 3) (plan: Evaluation).

Every tier-2 and tier-3 task is absent from training, so the task-mean and task-median baselines
(and those inside the elapsed-time and geometry baselines) predict the mean or the median over all
training rollouts.
Tier-3 task ids restart at 0 in each suite and overlap the training tasks' ids, so the scored
steps get suite-unique task ids before prediction (`_unseen_task_ids`), and scenes and strata are
passed to `metrics.evaluate` as suite/task/scene strings, so the suites never share a scene or
a task.

Tier 3 is scored pooled and per suite. Next to the tier-1 metrics it reports the within-task
rank correlation at t = 0 (`spearman_within_t0`): the stock scenes of one task differ little,
and pooled over tasks the rank correlation mostly says whether the predictor orders the tasks.

The geometry baseline needs every object of interest to have a pose; a fixture (a stove, a
cabinet in some libero_10 tasks) has none, so its geometry is NaN. The geometry baseline is then
scored only on the rollouts with complete geometry, in a separate evaluation whose task-mean
reference is scored on the same rollouts; the result says which and how many were skipped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..manifest import OBJECT, TIER3_SUITES
from .dataset import Dataset, DEFAULT_FEATURE, Feature, Steps, describe_feature, scene_keys, task_keys
from .geometry import load_with_geometry
from .metrics import N_BOOT, evaluate, noise_floor_or_none, point_metrics, spearman, t0_prediction_ranges
from .probes import GEOMETRY_FIT_ON, GeometryBaseline, Predictor, fitted_alphas
from .render import (ci_cell, compared_sentence, feature_sentence, interval_sentence, paired_rows, predictor_rows,
                     table_head)
from .splits import success_rates, successful
from .tier1 import TABLE_COLUMNS, compared_probe, geometry_design, predictor_note, probe_pairs, table_predictors

TIERS = ("tier2", "tier3")
# Task ids of the scored steps of a suite are offset by this times the suite's index in SUITES.
SUITES = (OBJECT, *TIER3_SUITES)
SUITE_TASK_OFFSET = 1000


def transfer_metrics(steps: Steps, pred: np.ndarray) -> dict[str, float]:
    """`metrics.point_metrics` plus `spearman_within_t0`: the rank correlation of predicted and true
    task time at t = 0 within each task, averaged over the tasks where it is defined (NaN for a
    constant prediction, such as the task-mean baseline's)."""
    out = point_metrics(steps, pred)
    t0 = steps.t == 0
    y, p, task = steps.remaining[t0], np.asarray(pred, float)[t0], steps.task_id[t0]
    rhos = [spearman(y[task == k], p[task == k]) for k in np.unique(task) if (task == k).sum() > 2]
    rhos = [r for r in rhos if np.isfinite(r)]
    out["spearman_within_t0"] = float(np.mean(rhos)) if rhos else float("nan")
    return out


def _unseen_task_ids(steps: Steps, suite: np.ndarray) -> Steps:
    offset = np.array([SUITES.index(s) for s in suite]) * SUITE_TASK_OFFSET
    return Steps(**{**steps.__dict__, "task_id": steps.task_id + offset})


def _complete_geometry(steps: Steps) -> np.ndarray:
    """Per row: whether its rollout's geometry at t = 0 (what the geometry baseline reads) is complete."""
    t0 = steps.t == 0
    ok_rollouts = steps.rollout[t0][np.isfinite(steps.geometry[t0]).all(1)]
    return np.isin(steps.rollout, ok_rollouts)


def _score(test: Steps, labels: dict[str, np.ndarray], preds: dict[str, np.ndarray], geometry: GeometryBaseline | None,
           n_boot: int, seed: int, pairs: list[tuple[str, str]] | None = None) -> dict:
    """Evaluate `preds` on all rows of `test` (with the paired differences of `pairs`); the
    geometry baseline on the rows it can score."""
    out = {}
    preds = dict(preds)
    if geometry is not None:
        ok = _complete_geometry(test)
        if ok.all():
            preds[geometry.name] = geometry.predict(test)
        elif ok.any():
            sub = test.subset(ok)
            gpreds = {"task_mean": preds["task_mean"][ok], geometry.name: geometry.predict(sub)}
            out["geometry"] = {
                "evaluation": evaluate(sub, gpreds, reference="task_mean", metric_fn=transfer_metrics, n_boot=n_boot,
                                       seed=seed, scene=labels["scene"][ok], stratum=labels["stratum"][ok]),
                "t0_predictions": t0_prediction_ranges(sub, gpreds),
                **_skipped(test, labels, ok),
            }
        else:
            out["geometry"] = {"evaluation": None, **_skipped(test, labels, ok)}
    out["evaluation"] = evaluate(test, preds, reference="task_mean", metric_fn=transfer_metrics, n_boot=n_boot,
                                 seed=seed, scene=labels["scene"], stratum=labels["stratum"], pairs=pairs)
    out["t0_predictions"] = t0_prediction_ranges(test, preds)
    return out


def _skipped(test: Steps, labels: dict, ok: np.ndarray) -> dict:
    t0 = test.t == 0
    skipped = sorted(set(labels["stratum"][t0 & ~ok]))
    return {
        "n_rollouts": int(len(np.unique(test.rollout[ok]))),
        "n_skipped_rollouts": int(len(np.unique(test.rollout[~ok]))),
        "skipped_tasks": skipped,
    }


def transfer_tables(
    root: Path | Dataset,
    feature: Feature = DEFAULT_FEATURE,
    cache_dir: Path | None = None,
    geometry_cache_dir: Path | None = None,
    workers: int = 1,
    predictors: list[Predictor] | None = None,
    tiers=TIERS,
    n_boot: int = N_BOOT,
    seed: int = 0,
    geometry_fit_on: str = GEOMETRY_FIT_ON,
    compare: Feature | None = None,
    rollouts: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """Per tier: the predictors of the tier-1 table (tier1.table_predictors), fitted on all
    inference steps of the fit split, scored on all inference steps of the tier's successful
    rollouts with `transfer_metrics` and scene-resampling intervals. `groups` holds the pooled
    evaluation ("all") and, for tier 3, one per suite. Given a `Dataset`, the geometry baseline is
    left out unless the dataset already has geometry.

    `compare` and `rollouts` as in `tier1.tier1_table`: the point probe fitted on a second feature
    (row `point_probe_compared`) with the paired difference in each group's `evaluation["paired"]`,
    and the table of every record for the noise floor and the success rates."""
    ds = load_with_geometry(root, feature, cache_dir, geometry_cache_dir, workers)
    train = ds.steps(successful(ds.rollouts, "fit"), feature)
    if len(train) == 0:
        raise ValueError("no successful fit rollouts")
    models = [p.fit(train) for p in predictors or table_predictors(train.geometry is not None, geometry_fit_on)]
    compared = None if compare is None else compared_probe(ds, compare)
    fitted = fitted_alphas(models + ([compared] if compared else []))
    geometry = next((m for m in models if isinstance(m, GeometryBaseline)), None)
    others = [m for m in models if m is not geometry]

    r = ds.rollouts
    every_record = r if rollouts is None else rollouts
    out = {}
    for tier in tiers:
        mask = successful(r, tier)
        if not mask.any():
            continue
        steps = ds.steps(mask, feature)
        suite = r["suite"].to_numpy(str)[steps.rollout]
        labels = {"suite": suite, "stratum": task_keys(suite, steps.task_id),
                  "scene": scene_keys(suite, steps.task_id, steps.scene_id)}
        steps = _unseen_task_ids(steps, suite)
        preds = {m.name: m.predict(steps) for m in others}
        pairs = probe_pairs(preds)
        if compared is not None:
            preds[compared.name] = compared.predict(ds.steps(mask, compare))
            pairs.append(("point_probe", compared.name))
        groups = {"all": _score(steps, labels, preds, geometry, n_boot, seed, pairs)}
        if tier == "tier3":
            for s in sorted(set(suite)):
                keep = suite == s
                groups[s] = _score(steps.subset(keep), {k: v[keep] for k, v in labels.items()},
                                   {k: v[keep] for k, v in preds.items()}, geometry, n_boot, seed, pairs)
        out[tier] = {
            "tier": tier,
            "feature": describe_feature(feature),
            **({} if compare is None else {"compared_feature": describe_feature(compare)}),
            "geometry_fit_on": geometry_design(models),
            "groups": groups,
            "noise_floor": noise_floor_or_none(every_record, split=tier, n_boot=n_boot, seed=seed),
            "fitted": fitted,
            "n_fit_rollouts": int(len(np.unique(train.rollout))),
            "n_fit_steps": len(train),
            "success_rates": success_rates(every_record),
        }
    return out


COLUMNS = TABLE_COLUMNS + (("spearman_within_t0", "within-task Spearman t=0", ".2f"),)
TITLES = {
    "tier2": "Tier 2: unseen libero_object tasks 7-9",
    "tier3": "Tier 3: libero_spatial and libero_10 stock scenes",
}
GROUP_TITLES = {"all": "Pooled over suites", "libero_spatial": "libero_spatial", "libero_10": "libero_10"}


def _geometry_note(geo: dict) -> str:
    skipped = ", ".join(geo["skipped_tasks"])
    if geo["evaluation"] is None:
        return (f"geometry: not scored. All {geo['n_skipped_rollouts']} rollouts are of tasks whose objects of "
                f"interest include a fixture with no pose (NaN geometry): {skipped}.")
    total = geo["n_rollouts"] + geo["n_skipped_rollouts"]
    return (f"geometry (*) is scored on {geo['n_rollouts']} of {total} rollouts ({geo['evaluation']['n_scenes']} "
            f"scenes): the {geo['n_skipped_rollouts']} rollouts of tasks whose objects of interest include a fixture "
            f"with no pose (NaN geometry) are skipped ({skipped}). Its difference is against task_mean on the same "
            "rollouts.")


def render_transfer(result: dict, title: str | None = None) -> str:
    """One tier's table as Markdown: one table per group (pooled, and per suite for tier 3), each
    cell the value with its scene-resampling interval; with a compared feature, the paired
    difference rows too."""
    first = result["groups"]["all"]["evaluation"]
    compared = f"{compared_sentence(result['compared_feature'])} " if "compared_feature" in result else ""
    lines = [
        f"# {title or TITLES.get(result['tier'], result['tier'])}",
        "",
        f"{feature_sentence(result['feature'])} {compared}Every predictor is fitted once on "
        f"{result['n_fit_rollouts']} successful fit-split rollouts of the seen tasks ({result['n_fit_steps']} inference "
        "steps), with no retraining, and scored on all inference steps of the successful rollouts below. None of these "
        "tasks is in training, so task_mean and task_median (and those inside the elapsed-time rows and geometry) are "
        f"the mean and the median over all training rollouts. {interval_sentence(first['level'], first['n_boot'])} Scenes and tasks are keyed by suite, "
        "so suites never share one. Spearman t=0 is the rank correlation over all scored rollouts; within-task "
        "Spearman t=0 is averaged over tasks (n/a for a constant prediction such as task_mean).",
        "",
    ]
    for group, g in result["groups"].items():
        ev = g["evaluation"]
        geo = g.get("geometry")
        lines += [
            f"## {GROUP_TITLES.get(group, group)}" if len(result["groups"]) > 1 else "## Table",
            "",
            f"{ev['n_rollouts']} rollouts, {ev['n_steps']} inference steps, {ev['n_scenes']} scenes.",
            "",
            *table_head(COLUMNS),
            *predictor_rows(ev, COLUMNS),
            *paired_rows(ev, COLUMNS),
        ]
        if geo is not None and geo["evaluation"] is not None:
            lines += predictor_rows(geo["evaluation"], COLUMNS, names={"geometry"}, mark=" (*)")
        if geo is not None:
            lines += ["", _geometry_note(geo)]
        lines.append("")
    floor = result.get("noise_floor")
    if floor is not None:
        lines += [
            f"Noise floor ({result['tier']} seed scenes): MAE t=0 {ci_cell(floor['mae_t0'])} steps; within-scene "
            f"SD {floor['sd']:.1f} [{floor['sd_ci'][0]:.1f}, {floor['sd_ci'][1]:.1f}] from {floor['n_rollouts']} "
            f"successful rollouts over {floor['n_scenes']} scenes with at least two successful noise seeds.",
            "",
        ]
    return "\n".join(lines + [predictor_note(result.get("geometry_fit_on")), ""])
