"""The layer-0 input step (issue #14): the point probe and the distribution probe on `embed`, the
tokens presented to Gemma (the input to VLM layer 0), next to the chosen VLM feature, on tiers 1-2.

Only the records of the layer-0 set (`selection.layer0_rollouts`) are opened: the backfill filled
`embed` in those alone. Success rates and the noise floor come from every record's summary.

  1. Pooling: `embed` under each of the four poolings, scored as feature selection scores a
     candidate (`selection.score`: fitted on the fit split, val MAE over all inference steps); the
     lowest wins. The chosen VLM feature's val MAE is reported alongside.
  2. Tier 1: the tier-1 table's predictors on the chosen layer-0 input, plus the point probe on the
     chosen VLM feature, and the paired layer-0-minus-chosen difference (`tier1.tier1_table` with
     `compare`).
  3. Tier 2: the same predictors, fitted once, scored with no retraining (`transfer.transfer_tables`
     with tier 2 alone and `compare`).
  4. Distribution: the softmax probe and its quantile cross-check on each feature, scored on tiers
     1 and 2, with paired layer-0-minus-chosen differences (`distribution.evaluate_distribution`
     with `compare`). The extra-noise-seed sets are not in the layer-0 set, so they are not scored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..policy import POOLS
from .dataset import Dataset, Feature, FeatureSpec, as_specs, load_dataset, read_rollouts
from .distribution import eval_sets, evaluate_distribution, render_distribution
from .geometry import add_geometry
from .metrics import N_BOOT
from .probes import GEOMETRY_FIT_ON
from .selection import LAYER0_SPLITS, SELECTION_CRITERION, layer0_rollouts, score
from .splits import successful
from .tier1 import render_tier1, tier1_table
from .transfer import render_transfer, transfer_tables

EMBED_CANDIDATES = tuple(FeatureSpec(source="embed", layer=0, pool=p) for p in POOLS)
# The layer-0 set's features and geometry go in this subdirectory of the step's --cache, so they
# never overwrite the whole-dataset cache there (a cache holds one set of rollouts).
CACHE_SUBDIR = "layer0"


def load_layer0(root: Path, compare: Feature, cache_dir: Path | None = None, workers: int = 1) -> Dataset:
    """The layer-0 set of `root` with every `embed` candidate and the `compare` feature. Records
    outside the set are never opened. `cache_dir` must be the layer-0 set's own cache."""
    return load_dataset(root, (*EMBED_CANDIDATES, compare), cache_dir, workers, keep=layer0_rollouts)


def layer0_set_summary(ds: Dataset) -> dict:
    """Rollouts and inference steps of the loaded layer-0 set, per split."""
    r = ds.rollouts
    per_split = {}
    for split in LAYER0_SPLITS:
        rows = np.flatnonzero(successful(r, split))
        per_split[split] = {"n_rollouts": int(len(rows)), "n_steps": int(np.isin(ds.step_rollout, rows).sum())}
    return {"n_rollouts": int(len(r)), "n_steps": int(len(ds.step_t)), "splits": per_split}


def choose_pooling(ds: Dataset, compare: Feature) -> dict:
    """Each `embed` pooling scored on validation as feature selection scores a candidate; the
    lowest val MAE over all inference steps is chosen. `compare` is scored the same way, for
    reference only."""
    candidates = [score(ds, (s,)) for s in EMBED_CANDIDATES]
    chosen = min(candidates, key=lambda c: c["val_mae"])
    return {
        "criterion": SELECTION_CRITERION,
        "candidates": candidates,
        "chosen": chosen,
        "compared": score(ds, as_specs(compare)),
        "n_fit_rollouts": int(successful(ds.rollouts, "fit").sum()),
        "n_val_rollouts": int(successful(ds.rollouts, "val").sum()),
    }


def chosen_pooling(choice: dict) -> FeatureSpec:
    return FeatureSpec(**choice["chosen"]["features"][0])


def layer0_note(layer0_set: dict) -> str:
    """The sentence under every table of the step: what was loaded."""
    splits = ", ".join(f"{k} {v['n_rollouts']} ({v['n_steps']} steps)" for k, v in layer0_set["splits"].items())
    return (f"Layer-0 set: {layer0_set['n_rollouts']} successful main-dataset rollouts, {layer0_set['n_steps']} "
            f"inference steps ({splits}); no other record is opened. Success rates and the noise floor are from "
            "every record's summary.")


TITLES = {
    "tier1": "Layer-0 input, tier 1: baselines, controls, the point probe and the chosen VLM feature",
    "tier2": "Layer-0 input, tier 2: unseen libero_object tasks 7-9, no retraining",
    "distribution": "Layer-0 input: distribution probes on tiers 1 and 2",
}


def layer0_results(root: Path, compare: Feature, cache_dir: Path | None = None, workers: int = 1,
                   n_boot: int = N_BOOT, seed: int = 0, geometry_fit_on: str = GEOMETRY_FIT_ON) -> dict:
    """Every output of the step, {stem: (result, Markdown)}: the pooling choice, then the tier-1
    and tier-2 tables and the distribution probes on the chosen pooling, each next to `compare`.
    `cache_dir` holds the layer-0 set's features and geometry only."""
    ds = add_geometry(load_layer0(root, compare, cache_dir, workers), root, cache_dir, workers)
    every_record = read_rollouts(root)
    layer0_set = layer0_set_summary(ds)
    note = layer0_note(layer0_set)

    pooling = {"layer0_set": layer0_set, **choose_pooling(ds, compare)}
    out = {"pooling": (pooling, render_pooling(pooling))}
    feature = chosen_pooling(pooling)
    tier1 = {"layer0_set": layer0_set, **tier1_table(ds, feature, compare=compare, rollouts=every_record,
                                                     n_boot=n_boot, seed=seed, geometry_fit_on=geometry_fit_on)}
    out["tier1_table"] = (tier1, f"{render_tier1(tier1, TITLES['tier1'])}\n{note}\n")
    tier2 = {"layer0_set": layer0_set, **transfer_tables(ds, feature, tiers=("tier2",), compare=compare,
                                                         rollouts=every_record, n_boot=n_boot, seed=seed,
                                                         geometry_fit_on=geometry_fit_on)["tier2"]}
    out["tier2_table"] = (tier2, f"{render_transfer(tier2, TITLES['tier2'])}\n{note}\n")
    dist = evaluate_distribution(ds, feature, compare=compare, rollouts=every_record, n_boot=n_boot, seed=seed)
    # The distribution step on every record also scores the extra noise seeds and tier 3; they are
    # not in the layer-0 set.
    not_scored = sorted(set(eval_sets(every_record)) - set(dist["tiers"]))
    dist = {"layer0_set": layer0_set, **dist, "sets_not_scored": not_scored}
    unscored = f"Not scored (not in the layer-0 set): {', '.join(not_scored)}. " if not_scored else ""
    out["distribution"] = (dist, f"{render_distribution(dist, TITLES['distribution'])}\n{unscored}{note}\n")
    return out


def render_pooling(result: dict) -> str:
    s = result["layer0_set"]
    lines = [
        "# Layer-0 input: pooling chosen on validation",
        "",
        f"Candidates: the layer-0 input (embed, the tokens presented to Gemma) under each pooling. Each is the point "
        f"probe fitted on {result['n_fit_rollouts']} successful fit rollouts ({s['splits']['fit']['n_steps']} "
        f"inference steps) and scored on {result['n_val_rollouts']} successful val rollouts "
        f"({s['splits']['val']['n_steps']} inference steps). Criterion: {result['criterion']}. Errors in control "
        "steps.",
        "",
        f"**Chosen: {result['chosen']['name']}.**",
        "",
        "| feature | val MAE all steps | val MAE t=0 | penalty |",
        "|---|---|---|---|",
    ]
    for c in result["candidates"]:
        mark = " (chosen)" if c["name"] == result["chosen"]["name"] else ""
        lines.append(f"| {c['name']}{mark} | {c['val_mae']:.2f} | {c['val_mae_t0']:.2f} | {c['alpha']:.3g} |")
    c = result["compared"]
    lines.append(f"| {c['name']} (chosen VLM feature, reference) | {c['val_mae']:.2f} | {c['val_mae_t0']:.2f} | "
                 f"{c['alpha']:.3g} |")
    return "\n".join(lines + [""])
