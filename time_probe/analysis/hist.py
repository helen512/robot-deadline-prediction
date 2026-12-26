"""Histograms of a quantity over groups: one pooled panel plus one small panel per group, on shared
bins and a shared x-axis. Used by the `hist` command for the task time of one split's successful
main-dataset rollouts (`splits.successful`), grouped by task.

`histogram_data`, `render_histogram` and `plot_histogram` know nothing about rollouts: for other data,
pass any {group name: values} mapping to `histogram_data` and its result to the other two.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..manifest import HORIZON
from .dataset import task_keys
from .palette import GRID, PROBE, SURFACE, TEXT, TEXT_2
from .splits import in_split, successful

BIN_WIDTH = HORIZON  # control steps: one executed action chunk per bin
MAX_COLUMNS = 4


def _stats(values: np.ndarray, edges: np.ndarray) -> dict:
    return {
        "n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "min": float(values.min()), "max": float(values.max()),
        "counts": np.histogram(values, edges)[0].tolist(),
    }


def histogram_data(groups: dict[str, np.ndarray], bin_width: float, title: str, quantity: str, unit: str,
                   counted: str, note: str = "") -> dict:
    """Counts and summary statistics of every group and of all groups pooled. Bins are
    [k * bin_width, (k + 1) * bin_width); `quantity` and `unit` label the x-axis, `counted` the y-axis."""
    groups = {k: np.asarray(v, float) for k, v in groups.items()}
    empty = [k for k, v in groups.items() if len(v) == 0]
    if empty or not groups:
        raise ValueError(f"nothing to plot in groups {empty}" if empty else "no groups to plot")
    pooled = np.concatenate(list(groups.values()))
    lo = int(np.floor(pooled.min() / bin_width))
    hi = int(np.floor(pooled.max() / bin_width)) + 1
    edges = np.arange(lo, hi + 1) * bin_width
    return {
        "title": title, "quantity": quantity, "unit": unit, "counted": counted, "note": note,
        "bin_width": bin_width, "bin_edges": edges.tolist(),
        "pooled": _stats(pooled, edges), "groups": {k: _stats(v, edges) for k, v in groups.items()},
    }


def task_time_histogram(rollouts: pd.DataFrame, split: str, bin_width: float = BIN_WIDTH) -> dict:
    """`histogram_data` of the task times in `split`, per task. `rollouts` is `dataset.read_rollouts`."""
    main = in_split(rollouts, split)
    if not main.any():
        raise ValueError(f"no main-dataset rollouts in split {split!r}; splits: {sorted(set(rollouts['split']))}")
    ok = successful(rollouts, split)
    done = rollouts[ok]
    keys = task_keys(done["suite"], done["task_id"])
    times = done["task_time"].to_numpy(float)
    failed = int(main.sum() - ok.sum())
    note = (f"{int(ok.sum())} successful main-dataset rollouts (noise seed 0, execution horizon {HORIZON}); "
            f"{failed} of {int(main.sum())} failed and have no task time, so they are not shown.")
    return histogram_data(
        {str(k): times[keys == k] for k in sorted(set(keys), key=lambda k: (k.split("/")[0], int(k.split("/")[1])))},
        bin_width, title=f"Task time, {split} split", quantity="task time", unit="control steps",
        counted="rollouts", note=note)


def render_histogram(result: dict) -> str:
    lines = [f"# {result['title']}", "",
             f"{result['note']} Bins are {result['bin_width']:g} {result['unit']} wide.".strip(), "",
             f"| group | {result['counted']} | mean | median | SD | min | max |", "|---|---|---|---|---|---|---|"]
    for name, s in (("all", result["pooled"]), *result["groups"].items()):
        sd = "–" if s["sd"] is None else f"{s['sd']:.1f}"
        lines.append(f"| {name} | {s['n']} | {s['mean']:.1f} | {s['median']:.1f} | {sd} | {s['min']:g} | {s['max']:g} |")
    edges = result["bin_edges"]
    lines += ["", f"Pooled {result['counted']} per bin:", "", f"| {result['quantity']} ({result['unit']}) "
              f"| {result['counted']} |", "|---|---|"]
    for a, b, c in zip(edges[:-1], edges[1:], result["pooled"]["counts"]):
        lines.append(f"| [{a:g}, {b:g}) | {c} |")
    return "\n".join(lines + [""])


def _panel(ax, stats: dict, result: dict, title: str, fontsize: float) -> None:
    edges, width = np.array(result["bin_edges"]), result["bin_width"]
    ax.set_facecolor(SURFACE)
    ax.bar(edges[:-1], stats["counts"], width=width * 0.88, align="edge", color=PROBE, lw=0, zorder=3)
    ax.axvline(stats["median"], color=TEXT, lw=1.4, zorder=4, label=f"median {stats['median']:.1f}")
    ax.axvline(stats["mean"], color=TEXT, lw=1.4, ls=(0, (2, 2)), zorder=4, label=f"mean {stats['mean']:.1f}")
    ax.set_title(title, color=TEXT, fontsize=fontsize + 1, loc="left")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=fontsize - 1, length=0)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_xlim(edges[0] - width / 2, edges[-1] + width / 2)
    ax.set_ylim(0, max(stats["counts"]) * 1.12)
    ax.legend(frameon=False, fontsize=fontsize - 1, loc="upper right", labelcolor=TEXT, handlelength=1.6)


def plot_histogram(result: dict, path: Path) -> None:
    """The pooled panel across the top and one panel per group below (none if there is one group).
    Every panel has the same bins and x-axis; the group panels share a y-axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = result["groups"] if len(result["groups"]) > 1 else {}
    cols = min(MAX_COLUMNS, len(groups)) or 1
    rows = -(-len(groups) // cols)
    height = 3.8 + 2.3 * rows
    fig = plt.figure(figsize=(10, height), dpi=150, facecolor=SURFACE, layout="constrained")
    grid = fig.add_gridspec(1 + rows, cols, height_ratios=[1.5] + [1.0] * rows)
    top = fig.add_subplot(grid[0, :])
    unit = f"{result['quantity']} ({result['unit']})"
    _panel(top, result["pooled"], result, f"all groups pooled (n = {result['pooled']['n']})", 9)
    top.set_ylabel(result["counted"], color=TEXT_2, fontsize=9)
    top.set_xlabel(unit, color=TEXT_2, fontsize=9)
    first = None
    for i, (name, stats) in enumerate(groups.items()):
        ax = fig.add_subplot(grid[1 + i // cols, i % cols], sharey=first)
        first = first or ax
        _panel(ax, stats, result, f"{name} (n = {stats['n']})", 8)
        if i % cols == 0:
            ax.set_ylabel(result["counted"], color=TEXT_2, fontsize=8)
        if i + cols >= len(groups):
            ax.set_xlabel(unit, color=TEXT_2, fontsize=8)
    if first is not None:
        first.set_ylim(0, max(max(s["counts"]) for s in groups.values()) * 1.12)
    fig.suptitle(f"{result['title']}\n\n", color=TEXT, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 1 - 0.42 / height, f"{result['note']} Bins: {result['bin_width']:g} {result['unit']}.".strip(),
             color=TEXT_2, fontsize=8, va="top")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
