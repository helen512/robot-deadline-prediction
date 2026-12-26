"""The layer x pooling sweep with the point probe fitted to the absolute error (probes.L1Probe).

Same candidates, splits and errors as the feature selection (selection.py): every
candidate is fitted on the successful fit-split rollouts, its penalty chosen by cross-validation
grouped by scene, and scored on the successful val-split rollouts. Two errors are shown for each:
the MAE of remaining time over all inference steps, and the MAE at t = 0 alone.

  - every VLM layer (0-17) under every pooling
  - layers 5, 11 and 17 concatenated, under every pooling
  - the action expert at layers 5, 11 and 17 and all three together (dual solver)
  - baselines: task mean and task median, counted down with the elapsed steps

Nothing is chosen: no chosen.json is written and the selection's files are left alone.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..policy import POOLS
from .dataset import Dataset, FeatureSpec, load_dataset
from .palette import GRID, MUTED, SERIES, SURFACE, TEXT, TEXT_2
from .probes import DualL1Probe, ElapsedTimeBaseline, ElapsedTimeMedianBaseline, L1Probe
from .selection import CONCAT_LAYERS, EXPERT_FEATURES, VLM_CANDIDATES, score, selection_rollouts
from .splits import successful

ERRORS = (("val_mae", "val MAE, all inference steps"), ("val_mae_t0", "val MAE at t = 0"))
STEM = "sweep_l1"


def _baselines(ds: Dataset) -> list[dict]:
    train = ds.steps(successful(ds.rollouts, "fit"), ())
    val = ds.steps(successful(ds.rollouts, "val"), ())
    out = []
    for b in (ElapsedTimeBaseline(), ElapsedTimeMedianBaseline()):
        err = np.abs(b.fit(train).predict(val) - val.remaining)
        out.append({"name": b.name, "val_mae": float(err.mean()), "val_mae_t0": float(err[val.t == 0].mean())})
    return out


def _scored(ds: Dataset, features, make_probe, dtype=np.float32) -> dict:
    r = score(ds, features, make_probe(), dtype)
    print(f"{r['name']:28s} val MAE {r['val_mae']:7.2f}  at t=0 {r['val_mae_t0']:7.2f}", flush=True)
    return r


def run_sweep(root: Path, cache_dir: Path | None = None, workers: int = 1, expert: bool = True) -> dict:
    """`cache_dir` holds the features of the selection rollouts only, as in selection.run_selection."""
    ds = load_dataset(root, VLM_CANDIDATES, cache_dir, workers, keep=selection_rollouts)
    result = {
        "loss": "mean absolute error + ridge penalty (probes.L1Probe)",
        "n_fit_rollouts": int(successful(ds.rollouts, "fit").sum()),
        "n_val_rollouts": int(successful(ds.rollouts, "val").sum()),
        "sweep": [_scored(ds, (s,), L1Probe) for s in VLM_CANDIDATES],
        "concat": [_scored(ds, tuple(FeatureSpec(layer=l, pool=p) for l in CONCAT_LAYERS), L1Probe) for p in POOLS],
        "baselines": _baselines(ds),
        "expert": [],
    }
    del ds
    if expert:
        ds = load_dataset(root, EXPERT_FEATURES, cache_dir, workers, keep=selection_rollouts)
        sets = [(s,) for s in EXPERT_FEATURES] + [EXPERT_FEATURES]
        result["expert"] = [_scored(ds, f, DualL1Probe, np.float16) for f in sets]
    return result


def _grid(result: dict, error: str) -> dict[str, list[float]]:
    """{pool: the error of each layer, in order} of the single-layer candidates."""
    out: dict[str, dict[int, float]] = {}
    for r in result["sweep"]:
        s = r["features"][0]
        out.setdefault(s["pool"], {})[s["layer"]] = r[error]
    return {p: [v[l] for l in sorted(v)] for p, v in out.items()}


def render_sweep(result: dict) -> str:
    lines = [
        "# Layer and pooling sweep, L1 point probe",
        "",
        f"Point probe fitted to the mean absolute error of remaining time, plus a ridge penalty, on all inference "
        f"steps of the {result['n_fit_rollouts']} successful fit-split rollouts; penalty chosen by cross-validation "
        f"grouped by scene, scored by MAE. Scored on the {result['n_val_rollouts']} successful val rollouts. Errors "
        "in control steps (0.05 s); the lowest of each column is bold. No feature is chosen here.",
        "",
    ]
    for error, title in ERRORS:
        grid = _grid(result, error)
        lines += [f"## {title[0].upper()}{title[1:]}", "", "| layer | " + " | ".join(grid) + " |", "|---|" + "---|" * len(grid)]
        best = {p: int(np.argmin(v)) for p, v in grid.items()}
        for l in range(len(next(iter(grid.values())))):
            cells = [f"**{v[l]:.2f}**" if best[p] == l else f"{v[l]:.2f}" for p, v in grid.items()]
            lines.append(f"| {l} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Both errors of the other candidates, and the baselines", "",
              "| candidate | val MAE, all inference steps | val MAE at t = 0 |", "|---|---|---|"]
    singles = [min(result["sweep"], key=lambda r: r[e]) for e, _ in ERRORS]
    labels = ["best single layer over all steps", "best single layer at t = 0"]
    rows = [(f"{l}: {r['name']}", r) for l, r in zip(labels, singles)]
    rows += [(r["name"], r) for r in (*result["concat"], *result["expert"], *result["baselines"])]
    lines += [f"| {n} | {r['val_mae']:.2f} | {r['val_mae_t0']:.2f} |" for n, r in rows]
    edge = [r["name"] for r in (*result["sweep"], *result["concat"], *result["expert"]) if r["alpha_at_grid_edge"]]
    lines += ["", "Penalty at the edge of its grid: " + (", ".join(edge) if edge else "none") + ".", ""]
    return "\n".join(lines)


def plot_sweep(result: dict, path: Path) -> None:
    """Both errors against the layer, one line per pooling, one panel per error; the counted-down
    task median is the grey reference line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150, facecolor=SURFACE)
    ref = {r["name"]: r for r in result["baselines"]}["elapsed_time_median"]
    for ax, (error, title) in zip(axes, ERRORS):
        ax.set_facecolor(SURFACE)
        grid = _grid(result, error)
        top = max(max(v) for v in grid.values())
        for (pool, v), color, marker in zip(grid.items(), SERIES, "osD^"):
            ax.plot(range(len(v)), v, color=color, lw=2, marker=marker, ms=5, label=pool, zorder=3)
            i = int(np.argmin(v))
            ax.plot(i, v[i], marker=marker, ms=9, mfc=SURFACE, mec=color, mew=2, zorder=4)
        if ref[error] <= top * 1.2:
            ax.axhline(ref[error], color=MUTED, lw=1, ls="--", zorder=2)
            ax.annotate(f"task median counted down: {ref[error]:.1f}", (6, ref[error]), xytext=(0, 3),
                        textcoords="offset points", color=TEXT_2, fontsize=8)
        ax.set_title(f"{title[0].upper()}{title[1:]}", color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("VLM layer", color=TEXT_2, fontsize=9)
        ax.set_ylabel("MAE (control steps)", color=TEXT_2, fontsize=9)
        ax.set_xticks(range(0, 18, 2))
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower right", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT, title=None)
    fig.text(0.01, 0.03, "L1 point probe. Hollow: lowest of each pooling. The two panels have different y scales, "
             "not starting at 0.", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_sweep(result: dict, out_dir: Path) -> str:
    """sweep_l1.csv (layer x pooling, the columns of the ridge sweep's sweep.csv), .json, .md and .png
    in `out_dir`; returns the Markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{STEM}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "pool", "val_mae", "val_mae_t0", "alpha"])
        for r in result["sweep"]:
            s = r["features"][0]
            w.writerow([s["layer"], s["pool"], f"{r['val_mae']:.4f}", f"{r['val_mae_t0']:.4f}", f"{r['alpha']:.6g}"])
    (out_dir / f"{STEM}.json").write_text(json.dumps(result, indent=1))
    report = render_sweep(result)
    (out_dir / f"{STEM}.md").write_text(report)
    plot_sweep(result, out_dir / f"{STEM}.png")
    return report
