"""Tier 1: fit on the fit split, score on the held-out tier-1 scenes of the seen tasks.

`tier1_table` is the table: probe, baselines and controls (probes.py), metrics with
scene-resampling intervals (metrics.evaluate), the noise floor and the success claim;
`render_tier1` writes it as Markdown.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import DEFAULT_FEATURE, Dataset, Feature, describe_feature
from .geometry import load_with_geometry
from .metrics import N_BOOT, evaluate, noise_floor_or_none, success_claim, t0_prediction_ranges
from .probes import (GEOMETRY_FIT_ON, ElapsedTimeBaseline, ElapsedTimeMedianBaseline, GeometryBaseline, L1Probe, Predictor,
                     RidgeProbe, ShuffledLabelControl, TaskMeanBaseline, TaskMedianBaseline, compared_name,
                     fitted_alphas)
from .render import (ci_cell, compared_sentence, feature_sentence, interval_sentence, paired_rows, predictor_rows,
                     table_head)
from .splits import success_rates, successful


def table_predictors(with_geometry: bool = True, geometry_fit_on: str = GEOMETRY_FIT_ON) -> list[Predictor]:
    """Point probe (and its squared-error version), the baselines and the shuffled-label controls, in
    table order."""
    geometry = [GeometryBaseline(fit_on=geometry_fit_on)] if with_geometry else []
    return [L1Probe(), RidgeProbe(), TaskMeanBaseline(), TaskMedianBaseline(), ElapsedTimeBaseline(),
            ElapsedTimeMedianBaseline(), *geometry, ShuffledLabelControl(), ShuffledLabelControl(n_permutations=1)]


# What the point probe is compared with beyond the task mean, as paired differences: the median
# baselines (the probe is fitted to the absolute error, so a mean is not the fair constant) and the
# squared-error probe (what the change of loss did).
PAIRED_WITH = ("task_median", "elapsed_time_median", "point_probe_l2")


def probe_pairs(names) -> list[tuple[str, str]]:
    """The paired differences of the point probe among the predictors `names`."""
    return [("point_probe", b) for b in PAIRED_WITH if "point_probe" in names and b in names]


GEOMETRY_NOTES = {
    "t0": "geometry is task_median plus a linear fit (absolute error) on the t = 0 target, basket and gripper positions and reach and carry "
    "distances, fitted at t = 0 and counting down after it",
    "all_steps": "geometry is elapsed_time_median plus a linear fit (absolute error) on the target, basket and gripper positions and reach and carry "
    "distances at each inference step, fitted on all inference steps as the probe is (design chosen on validation, "
    "results/selection/geometry_baseline.md)",
}


def predictor_note(geometry_fit_on: str | None) -> str:
    """What the rows other than the point probe are, under every point-predictor table (tiers 1-3)."""
    note = (
        "point_probe is fitted to the absolute error, point_probe_l2 to the squared error (ridge). elapsed_time is "
        "task_mean counting down; task_median and elapsed_time_median are the same with medians. shuffled_label_single is the point probe fitted at t = 0 on the "
        "training task times shuffled once within each task, counting down after t = 0; shuffled_label averages the "
        "predictions of 10 such fits on independent shuffles, which cancels their chance slopes and so pulls it "
        "towards task_mean."
    )
    return note if geometry_fit_on is None else f"{note} {GEOMETRY_NOTES[geometry_fit_on]}."


def geometry_design(models) -> str | None:
    """The design (GeometryBaseline.fit_on) of the geometry baseline among `models`, if any."""
    return next((m.fit_on for m in models if isinstance(m, GeometryBaseline)), None)


def compared_probe(ds: Dataset, compare: Feature) -> L1Probe:
    """The point probe fitted on the fit split with the `compare` feature, named `compared_name`."""
    probe = L1Probe().fit(ds.steps(successful(ds.rollouts, "fit"), compare))
    probe.name = compared_name(probe.name)
    return probe


def tier1_table(
    root: Path | Dataset,
    feature: Feature = DEFAULT_FEATURE,
    cache_dir: Path | None = None,
    geometry_cache_dir: Path | None = None,
    workers: int = 1,
    predictors: list[Predictor] | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
    geometry_fit_on: str = GEOMETRY_FIT_ON,
    compare: Feature | None = None,
    rollouts: pd.DataFrame | None = None,
) -> dict:
    """The tier-1 table: every predictor fitted on all inference steps of the fit split and scored
    on all inference steps of the tier-1 scenes (metrics.point_metrics), with intervals by
    resampling scenes and differences from the task-mean baseline; the noise floor of the tier-1
    seed scenes (None without extra-seed rollouts); and the success claim.

    Given a directory, the dataset is loaded with `feature` (cached in `cache_dir`) and the
    simulator geometry (cached in `geometry_cache_dir`). Given a `Dataset`, the geometry baseline
    is left out unless the dataset already has geometry.

    With `compare` (a second feature the dataset holds), the point probe fitted on it is scored
    too (row `point_probe_compared`), and `evaluation["paired"]` holds the point probe minus it on
    the same scene resamples. `rollouts` (default the dataset's) is the table the noise floor and
    the success rates come from: every record's, when the dataset holds only some rollouts."""
    ds = load_with_geometry(root, feature, cache_dir, geometry_cache_dir, workers)
    rollouts = ds.rollouts if rollouts is None else rollouts
    train = ds.steps(successful(ds.rollouts, "fit"), feature)
    test = ds.steps(successful(ds.rollouts, "tier1"), feature)
    if len(train) == 0 or len(test) == 0:
        raise ValueError(f"need fit and tier-1 rollouts; got {len(train)} fit steps, {len(test)} tier-1 steps")

    predictors = predictors or table_predictors(train.geometry is not None, geometry_fit_on)
    models = [p.fit(train) for p in predictors]
    predictions = {p.name: p.predict(test) for p in models}
    pairs = probe_pairs(predictions)
    if compare is not None:
        probe = compared_probe(ds, compare)
        predictions[probe.name] = probe.predict(ds.steps(successful(ds.rollouts, "tier1"), compare))
        models.append(probe)
        pairs.append(("point_probe", probe.name))
    ev = evaluate(test, predictions, reference="task_mean", n_boot=n_boot, seed=seed, pairs=pairs)
    compared = {} if compare is None else {"compared_feature": describe_feature(compare)}
    return {
        "feature": describe_feature(feature),
        **compared,
        "geometry_fit_on": geometry_design(models),
        "success_claim": success_claim(ev, "point_probe"),
        **({"success_claim_median": success_claim(ev, "point_probe", reference="task_median")}
           if "task_median" in predictions else {}),
        "evaluation": ev,
        "t0_predictions": t0_prediction_ranges(test, predictions),
        "noise_floor": noise_floor_or_none(rollouts, split="tier1", n_boot=n_boot, seed=seed),
        "fitted": fitted_alphas(models),
        "n_fit_rollouts": int(len(np.unique(train.rollout))),
        "n_fit_steps": len(train),
        "success_rates": success_rates(rollouts),
    }


TABLE_COLUMNS = (
    ("mae_t0", "MAE t=0 (steps)", ".1f"),
    ("mae_t0_s", "MAE t=0 (s)", ".2f"),
    ("diff_mae_t0", "minus task mean (steps)", "+.1f"),
    ("mae_rollout", "MAE over rollout (steps)", ".1f"),
    ("r2_within_t0", "within-task R² t=0", ".2f"),
    ("spearman_t0", "Spearman t=0", ".2f"),
)


def render_tier1(result: dict, title: str = "Tier 1: baselines, controls and the point probe") -> str:
    """The tier-1 table as Markdown: one row per predictor and the noise floor, each cell the value
    with its scene-resampling interval; with a compared feature, the paired difference rows too."""
    ev = result["evaluation"]
    compared = [compared_sentence(result["compared_feature"])] if "compared_feature" in result else []
    lines = [
        f"# {title}",
        "",
        " ".join([f"{feature_sentence(result['feature'])}", *compared, f"Fitted on {result['n_fit_rollouts']} "
                  f"successful fit-split rollouts ({result['n_fit_steps']} inference steps); scored on "
                  f"{ev['n_rollouts']} successful tier-1 rollouts ({ev['n_steps']} inference steps, {ev['n_scenes']} "
                  f"scenes). {interval_sentence(ev['level'], ev['n_boot'])}"]),
        "",
        f"**Success claim: {result['success_claim']['statement']}**",
        "",
        *([f"Against the task median instead: {result['success_claim_median']['statement']}", ""]
          if "success_claim_median" in result else []),
        *table_head(TABLE_COLUMNS),
        *predictor_rows(ev, TABLE_COLUMNS),
        *paired_rows(ev, TABLE_COLUMNS),
    ]
    floor = result.get("noise_floor")
    if floor is not None:
        row = {"mae_t0": floor["mae_t0"], "mae_t0_s": floor["mae_t0_s"]}
        lines.append("| noise floor | " + " | ".join(ci_cell(row.get(k), fmt) for k, _, fmt in TABLE_COLUMNS) + " |")
        lines += [
            "",
            f"Noise floor: {floor['n_rollouts']} successful rollouts over {floor['n_scenes']} tier-1 scenes with at "
            f"least two successful noise seeds; within-scene SD {floor['sd']:.1f} steps "
            f"[{floor['sd_ci'][0]:.1f}, {floor['sd_ci'][1]:.1f}]. Its MAE is that of a t = 0 predictor that knows "
            "each scene's mean task time.",
        ]
    return "\n".join(lines + ["", predictor_note(result.get("geometry_fit_on")), ""])
