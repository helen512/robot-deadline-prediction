"""Markdown pieces shared by the results tables (tier 1, tiers 2 and 3, distribution probes,
data-needed curve, action chunking): the value-with-interval cell, the feature and interval
sentences of each table's header, and the predictor rows and footnote of the point-predictor tables.
"""

from __future__ import annotations

import numpy as np


def ci_cell(entry: dict | None, fmt: str = ".1f") -> str:
    """`value [lo, hi]` of a {"value", "ci"} entry; empty for a missing entry, n/a for a non-finite value.
    An entry with a "seed_range" (the lowest and highest value over training seeds) adds `(lo to hi)`."""
    if entry is None:
        return ""
    if not np.isfinite(entry["value"]):
        return "n/a"
    lo, hi = entry["ci"]
    cell = f"{entry['value']:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"
    if "seed_range" in entry:
        a, b = entry["seed_range"]
        cell += f" ({a:{fmt}} to {b:{fmt}})"
    return cell


def feature_sentence(feature: dict) -> str:
    """The feature spec of a result file (dataset.describe_feature) as a sentence."""
    return f"Feature: {feature['source']} layer {feature['layer']}, {feature['pool']} pooling."


def interval_sentence(level: float, n_boot: int) -> str:
    return f"Brackets: {level:.0%} intervals from {n_boot} replicates resampling scenes within each task."


def predictor_rows(evaluation: dict, columns, names=None, mark: str = "") -> list[str]:
    """One Markdown row per predictor of a `metrics.evaluate` result. `columns` are (metric, header,
    format); the metric `diff_mae_t0` is the predictor's MAE at t = 0 minus the reference's."""
    out = []
    for name, metrics in evaluation["metrics"].items():
        if names is not None and name not in names:
            continue
        diff = evaluation.get("difference", {}).get(name, {})
        row = {**metrics, "diff_mae_t0": diff.get("mae_t0")}
        out.append(f"| {name}{mark} | " + " | ".join(ci_cell(row.get(k), fmt) for k, _, fmt in columns) + " |")
    return out


def paired_rows(evaluation: dict, columns) -> list[str]:
    """The `paired` differences of a `metrics.evaluate` result ("a minus b"), one Markdown row each."""
    return predictor_rows({"metrics": {f"{k} (paired)": v for k, v in evaluation.get("paired", {}).items()}}, columns)


def compared_sentence(feature: dict) -> str:
    """What the `*_compared` rows (probes.compared_name) of a table with a compared feature are."""
    return (f"Rows ending in _compared: the same probe fitted on the compared feature, {feature['source']} layer "
            f"{feature['layer']}, {feature['pool']} pooling, on the same rollouts.")


def table_head(columns) -> list[str]:
    return ["| predictor | " + " | ".join(c[1] for c in columns) + " |", "|---|" + "---|" * len(columns)]
