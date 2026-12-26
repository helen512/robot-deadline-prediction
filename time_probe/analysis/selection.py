"""Feature selection on validation scenes (plan: Features; issue #6).

Every candidate feature set is scored the same way: a point probe (L1Probe), its penalty chosen by
cross-validation grouped by scene within the fit split, is fitted on the fit split and scored on
the val split. The selection score is the mean absolute error of remaining time over all inference
steps of the successful val rollouts; the error at t = 0 is reported alongside. Only successful
main-dataset rollouts of the fit and val splits are read (`selection_rollouts`): no test tier is
used for any choice.

  1. Sweep: every VLM layer (0-17) under every pooling, one at a time.
  2. The best single layer is compared with layers 5, 11 and 17 concatenated, under the best
     layer's pooling. The lower validation error is the chosen feature spec.
  3. Secondary: the action expert at layers 5, 11 and 17 (final denoising step, 50 action tokens
     kept separate), one layer at a time and all three together, with the dual solver.
     Reported only; it is not a candidate for the chosen spec.

The chosen spec is written as `chosen.json` (`{"features": [{"source", "layer", "pool"}, ...]}`,
columns concatenated in order); `read_chosen` turns it back into the FeatureSpec tuple that
`load_dataset` and `Dataset.steps` take.

The geometry baseline's design is chosen the same way (`choose_geometry_baseline`): both designs
of probes.GeometryBaseline, fitted on the fit split and scored on the val split, with the same
criterion; written as `geometry_baseline.json` and `.md`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..policy import EXPERT_LAYERS, POOLS
from .dataset import N_VLM_LAYERS, Dataset, FeatureSpec, feature_name, load_dataset, read_rollouts
from .metrics import N_BOOT, evaluate, point_metrics
from .probes import (GEOMETRY_DESIGNS, DualL1Probe, ElapsedTimeBaseline, ElapsedTimeMedianBaseline, GeometryBaseline,
                     L1Probe, TaskMeanBaseline, TaskMedianBaseline)
from .render import interval_sentence, predictor_rows, table_head
from .splits import successful

VLM_CANDIDATES = tuple(FeatureSpec(layer=l, pool=p) for l in range(N_VLM_LAYERS) for p in POOLS)
# Compared with the best single layer, under that layer's pooling.
CONCAT_LAYERS = (5, 11, 17)
EXPERT_FEATURES = tuple(FeatureSpec(source="expert", layer=l, pool="tokens") for l in EXPERT_LAYERS)


def selection_rollouts(rollouts) -> np.ndarray:
    """The only rollouts selection reads: successful main-dataset rollouts of the fit and val splits."""
    return successful(rollouts, "fit") | successful(rollouts, "val")


# The splits the layer-0 input (`embed`) is backfilled on and scored on (issue #14): tier 3 is not.
LAYER0_SPLITS = ("fit", "val", "tier1", "tier2")


def layer0_rollouts(rollouts) -> np.ndarray:
    """The layer-0 rollout set, as a mask over `rollouts` (a `read_rollouts` table): successful
    main-dataset rollouts (noise seed 0, horizon 10) of the fit, val, tier-1 and tier-2 splits.
    The embed backfill fills exactly these records and the layer-0 analysis step reads only
    these; failures, extra noise seeds, other horizons and tier 3 are left out."""
    return np.logical_or.reduce([successful(rollouts, s) for s in LAYER0_SPLITS])


def layer0_rollout_ids(root: Path) -> list[str]:
    """The rollout ids of the layer-0 set in the records directory `root`, sorted. Read from the
    `.json` summaries only; no `.npz` is opened, so records lacking `embed` are fine."""
    rollouts = read_rollouts(root)
    return sorted(rollouts["rollout_id"][layer0_rollouts(rollouts)].tolist())


# How every candidate is scored (`score`) and chosen: the feature spec, the geometry design and the
# layer-0 input's pooling.
SELECTION_CRITERION = "val MAE of remaining time over all inference steps (fit on fit split, scored on val)"


def score(ds: Dataset, features: tuple[FeatureSpec, ...], probe=None, dtype=np.float32) -> dict:
    """Fit on the fit split, score on the val split."""
    probe = probe or L1Probe()
    train = ds.steps(successful(ds.rollouts, "fit"), features, dtype)
    val = ds.steps(successful(ds.rollouts, "val"), features, dtype)
    err = np.abs(probe.fit(train).predict(val) - val.remaining)
    return {
        "name": feature_name(features),
        "features": [s.to_json() for s in features],
        "width": int(train.X.shape[1]),
        "val_mae": float(err.mean()),
        "val_mae_t0": float(err[val.t == 0].mean()),
        "alpha": probe.alpha,
        "alpha_at_grid_edge": bool(probe.alpha in (probe.relative_alphas[[0, -1]] * len(train)).tolist()),
    }


def task_mean_baseline(ds: Dataset) -> dict:
    train = ds.steps(successful(ds.rollouts, "fit"))
    val = ds.steps(successful(ds.rollouts, "val")).at_t0()
    err = np.abs(TaskMeanBaseline().fit(train).predict(val) - val.remaining)
    return {"name": "task_mean", "val_mae_t0": float(err.mean())}


def select_vlm(ds: Dataset) -> dict:
    sweep = [score(ds, (s,)) for s in VLM_CANDIDATES]
    best = min(sweep, key=lambda r: r["val_mae"])
    pool = best["features"][0]["pool"]
    concat = score(ds, tuple(FeatureSpec(layer=l, pool=pool) for l in CONCAT_LAYERS))
    chosen = min((best, concat), key=lambda r: r["val_mae"])
    return {"sweep": sweep, "best_single": best, "concat": concat, "chosen": chosen}


def score_expert(ds: Dataset) -> list[dict]:
    sets = [(s,) for s in EXPERT_FEATURES] + [EXPERT_FEATURES]
    return [score(ds, f, DualL1Probe(), dtype=np.float16) for f in sets]


def run_selection(root: Path, cache_dir: Path | None = None, workers: int = 1) -> dict:
    """`cache_dir` holds the features of the selection rollouts only, so it must not be a cache of
    the whole dataset. VLM and expert features are loaded one after the other to bound memory."""
    ds = load_dataset(root, VLM_CANDIDATES, cache_dir, workers, keep=selection_rollouts)
    result = select_vlm(ds)
    result["task_mean"] = task_mean_baseline(ds)
    result["n_fit_rollouts"] = int(successful(ds.rollouts, "fit").sum())
    result["n_val_rollouts"] = int(successful(ds.rollouts, "val").sum())
    del ds
    ds = load_dataset(root, EXPERT_FEATURES, cache_dir, workers, keep=selection_rollouts)
    result["expert"] = score_expert(ds)
    return result


def chosen_by_user(path: Path) -> bool:
    """Whether the feature spec at `path` was picked by hand ("chosen_by": "user"); selection leaves
    such a file alone."""
    return Path(path).exists() and json.loads(Path(path).read_text()).get("chosen_by") == "user"


def write_selection(result: dict, out_dir: Path) -> None:
    """sweep.csv (layer x pooling), selection.json (everything) and chosen.json (the feature spec).
    A chosen.json picked by hand is kept (chosen_by_user); delete it to let selection choose."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "pool", "val_mae", "val_mae_t0", "alpha"])
        for r in result["sweep"]:
            s = r["features"][0]
            w.writerow([s["layer"], s["pool"], f"{r['val_mae']:.4f}", f"{r['val_mae_t0']:.4f}", f"{r['alpha']:.6g}"])
    (out_dir / "selection.json").write_text(json.dumps(result, indent=1))
    chosen = {
        "features": result["chosen"]["features"],
        "name": result["chosen"]["name"],
        "criterion": SELECTION_CRITERION,
        "val_mae": result["chosen"]["val_mae"],
        "val_mae_t0": result["chosen"]["val_mae_t0"],
    }
    if not chosen_by_user(out_dir / "chosen.json"):
        (out_dir / "chosen.json").write_text(json.dumps(chosen, indent=1))


def _geometry_metrics(steps, pred) -> dict[str, float]:
    """`metrics.point_metrics` plus the selection criterion, MAE over all inference steps."""
    out = point_metrics(steps, pred)
    out["mae_all_steps"] = float(np.abs(np.asarray(pred, float) - steps.remaining).mean())
    return out


def choose_geometry_baseline(ds: Dataset, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Both geometry-baseline designs (probes.GEOMETRY_DESIGNS) fitted on the fit split and scored
    on the val split, next to the task-mean, task-median and elapsed-time baselines, with scene-resampling
    intervals and differences from the t = 0 design. The chosen design has the lower val MAE over
    all inference steps, the criterion of the feature selection. `ds` must carry geometry."""
    train = ds.steps(successful(ds.rollouts, "fit"), ())
    val = ds.steps(successful(ds.rollouts, "val"), ())
    models = [GeometryBaseline(fit_on=d) for d in GEOMETRY_DESIGNS] + [
        TaskMeanBaseline(), TaskMedianBaseline(), ElapsedTimeBaseline(), ElapsedTimeMedianBaseline()]
    preds, alphas = {}, {}
    for m in models:
        name = f"geometry_{m.fit_on}" if isinstance(m, GeometryBaseline) else m.name
        preds[name] = m.fit(train).predict(val)
        if m.ridge_alpha is not None:
            alphas[name] = m.ridge_alpha
    ev = evaluate(val, preds, reference="geometry_t0", metric_fn=_geometry_metrics, n_boot=n_boot, seed=seed)
    mae = {d: ev["metrics"][f"geometry_{d}"]["mae_all_steps"]["value"] for d in GEOMETRY_DESIGNS}
    return {
        "criterion": SELECTION_CRITERION,
        "chosen": min(mae, key=mae.get),
        "val_mae_all_steps": mae,
        "ridge_alpha": alphas,
        "n_fit_rollouts": int(len(np.unique(train.rollout))),
        "evaluation": ev,
    }


GEOMETRY_COLUMNS = (
    ("mae_all_steps", "MAE all steps (criterion)", ".2f"),
    ("mae_t0", "MAE t=0", ".2f"),
    ("mae_rollout", "MAE over rollout", ".2f"),
    ("r2_within_t0", "within-task R² t=0", ".3f"),
    ("spearman_t0", "Spearman t=0", ".2f"),
)


def render_geometry_choice(result: dict) -> str:
    ev = result["evaluation"]
    lines = [
        "# Geometry baseline: design chosen on validation",
        "",
        f"Fitted on {result['n_fit_rollouts']} successful fit-split rollouts, scored on {ev['n_rollouts']} successful "
        f"val rollouts ({ev['n_steps']} inference steps). geometry_t0: task median plus a linear fit (absolute error) on the t = 0 geometry, "
        "fitted on the t = 0 steps, counting down. geometry_all_steps: elapsed time (median) plus a linear fit on the geometry at each "
        f"inference step, fitted on all steps. Errors in control steps. {interval_sentence(ev['level'], ev['n_boot'])}",
        "",
        f"**Chosen: {result['chosen']}** (criterion: {result['criterion']}).",
        "",
        *table_head(GEOMETRY_COLUMNS),
        *predictor_rows(ev, GEOMETRY_COLUMNS),
        *predictor_rows({"metrics": {"all_steps minus t0 (paired)": ev["difference"]["geometry_all_steps"]}},
                        GEOMETRY_COLUMNS),
        "",
        "Penalties: " + ", ".join(f"{k} {v:g}" for k, v in result["ridge_alpha"].items()) + ".",
        "",
    ]
    return "\n".join(lines)


def read_chosen(path: Path) -> tuple[FeatureSpec, ...]:
    """The feature spec in a json file, for `load_dataset(root, features)` and `Dataset.steps(mask,
    features)`: a selection's chosen.json (a "features" list, columns concatenated in order), or one
    spec's layer and pool (and source) at top level or under "feature"."""
    spec = json.loads(Path(path).read_text())
    if "features" in spec:
        return tuple(FeatureSpec(**f) for f in spec["features"])
    spec = spec.get("feature", spec)
    return (FeatureSpec(layer=spec["layer"], pool=spec["pool"], source=spec.get("source", "vlm")),)
