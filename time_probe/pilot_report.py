"""Check a pilot's pass criteria and write a short report.

Pass criteria (plan: "Pilot"), both required:
  1. Success rate at least 70% over the rectangle (one rollout per scene, noise seed 0).
  2. The spread of task time across scenes is at least twice the spread across noise seeds.
     Scene spread: standard deviation of task time over successful seed-0 rollouts.
     Seed spread: root mean of the per-scene variances over the 5 noise seeds, using scenes
     with at least 2 successful seeds.

Reads only the json metadata and npz file sizes. `write_pilot_report(rollouts, out)` writes
<out>/pilot_summary.json, <out>/report.md and <out>/target_position_vs_task_time.png;
`python -m time_probe.analysis all` runs it for every pilot directory, and
scripts/pilot_report.py for one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .scene import FULL_RECT

MIN_SUCCESS = 0.70
MIN_SPREAD_RATIO = 2.0


def load(rollout_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(rollout_dir).glob("*.json"))]


def task_stats(rows: list[dict]) -> dict:
    seed0 = [r for r in rows if r["noise_seed"] == 0]
    ok0 = [r for r in seed0 if r["success"]]
    scene_sd = float(np.std([r["task_time_steps"] for r in ok0], ddof=1)) if len(ok0) > 1 else float("nan")

    # Scene ids repeat across tasks, so a scene is (task, scene id).
    by_scene: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        by_scene.setdefault((r["task_id"], r["scene_id"]), []).append(r)
    seed_vars, seed_scenes = [], []
    for (tid, sid), rs in sorted(by_scene.items()):
        if len(rs) < 2:
            continue
        times = [r["task_time_steps"] for r in rs if r["success"]]
        seed_scenes.append(
            {"task_id": tid, "scene_id": sid, "n_seeds": len(rs), "n_success": len(times), "task_times": times}
        )
        if len(times) >= 2:
            seed_vars.append(np.var(times, ddof=1))
    seed_sd = float(np.sqrt(np.mean(seed_vars))) if seed_vars else float("nan")
    return {
        "n_scenes": len(seed0),
        "n_success_seed0": len(ok0),
        "success_rate_seed0": len(ok0) / len(seed0) if seed0 else float("nan"),
        "success_rate_all": sum(r["success"] for r in rows) / len(rows),
        "task_time_seed0": {
            "mean": float(np.mean([r["task_time_steps"] for r in ok0])) if ok0 else None,
            "min": min((r["task_time_steps"] for r in ok0), default=None),
            "max": max((r["task_time_steps"] for r in ok0), default=None),
        },
        "scene_sd_steps": scene_sd,
        "seed_sd_steps": seed_sd,
        "spread_ratio": scene_sd / seed_sd if seed_sd and seed_sd > 0 else float("nan"),
        "seed_scenes": seed_scenes,
    }


def summarize(rows: list[dict], npz_mb: list[float]) -> dict:
    """Per-task and pooled spreads, the two criteria, and run statistics."""
    tasks = sorted({r["task_id"] for r in rows})
    per_task = {str(t): task_stats([r for r in rows if r["task_id"] == t]) for t in tasks}
    pooled = task_stats(rows)
    # Pooled scene spread mixes the tasks' means, so pool the within-task variances instead.
    scene_var = [s["scene_sd_steps"] ** 2 for s in per_task.values() if np.isfinite(s["scene_sd_steps"])]
    pooled["scene_sd_steps"] = float(np.sqrt(np.mean(scene_var))) if scene_var else float("nan")
    pooled["spread_ratio"] = (
        pooled["scene_sd_steps"] / pooled["seed_sd_steps"] if pooled["seed_sd_steps"] > 0 else float("nan")
    )
    passed_success = pooled["success_rate_seed0"] >= MIN_SUCCESS
    passed_spread = pooled["spread_ratio"] >= MIN_SPREAD_RATIO
    disturbed = [r["rollout_id"] for r in rows if max(r["scene"].get("settle_shift_xy_m", [0])) > 0.01]
    return {
        "n_rollouts": len(rows),
        "pooled": {k: v for k, v in pooled.items() if k != "seed_scenes"},
        "per_task": per_task,
        "criteria": {
            "success_rate_seed0": pooled["success_rate_seed0"],
            "min_success": MIN_SUCCESS,
            "passed_success": bool(passed_success),
            "spread_ratio": pooled["spread_ratio"],
            "min_spread_ratio": MIN_SPREAD_RATIO,
            "passed_spread": bool(passed_spread),
            "passed": bool(passed_success and passed_spread),
        },
        "rollouts_with_settle_slide_over_1cm": disturbed,
        "wall_s_mean": float(np.mean([r["wall_s"] for r in rows])),
        "infer_ms_mean": float(np.mean([r["infer_ms_mean"] for r in rows])),
        "npz_mb_mean": float(np.mean(npz_mb)) if npz_mb else None,
    }


def plot(rows: list[dict], tasks: list[int], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 4.6), squeeze=False)
    seed0 = [r for r in rows if r["noise_seed"] == 0]
    times = [r["task_time_steps"] for r in seed0 if r["success"]]
    vmin, vmax = (min(times), max(times)) if times else (0, 1)
    for ax, t in zip(axes[0], tasks):
        rs = [r for r in seed0 if r["task_id"] == t]
        ok = [r for r in rs if r["success"]]
        bad = [r for r in rs if not r["success"]]
        sc = ax.scatter(
            [r["target_xy"][0] for r in ok], [r["target_xy"][1] for r in ok],
            c=[r["task_time_steps"] for r in ok], cmap="viridis", vmin=vmin, vmax=vmax, s=46, label="success",
        )
        ax.scatter([r["target_xy"][0] for r in bad], [r["target_xy"][1] for r in bad], marker="x", c="crimson", s=46, label="failure")
        bx = [r["basket_xy"] for r in rs]
        ax.scatter([b[0] for b in bx], [b[1] for b in bx], marker="s", c="0.4", s=30, label="basket")
        # Rollouts from before target_rect was recorded (the first pilot) used FULL_RECT.
        x0, x1, y0, y1 = rs[0].get("target_rect", FULL_RECT) if rs else FULL_RECT
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], c="0.6", lw=1)
        ax.set_title(f"libero_object task {t}: {rs[0]['instruction'] if rs else ''}", fontsize=9)
        ax.set_xlabel("target x (m)")
        ax.set_ylabel("target y (m)")
        ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="upper left")
    fig.colorbar(sc, ax=axes[0].tolist(), label="task time (control steps)")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def render(summary: dict, tasks: list[int]) -> str:
    per_task, pooled = summary["per_task"], summary["pooled"]
    lines = [
        "# Pilot results",
        "",
        f"{summary['n_rollouts']} rollouts, libero_object tasks {tasks}, execution horizon 10.",
        "",
        "| | " + " | ".join(f"task {t}" for t in tasks) + " | pooled |",
        "|---|" + "---|" * (len(tasks) + 1),
    ]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(per_task[str(t)]) for t in tasks) + f" | {fn(pooled)} |")

    row("success rate, seed 0", lambda s: f"{s['success_rate_seed0']:.0%} ({s['n_success_seed0']}/{s['n_scenes']})")
    row("success rate, all rollouts", lambda s: f"{s['success_rate_all']:.0%}")
    row("task time mean (min–max)", lambda s: (
        f"{s['task_time_seed0']['mean']:.0f} ({s['task_time_seed0']['min']}–{s['task_time_seed0']['max']})"
        if s["task_time_seed0"]["mean"] is not None else "–"))
    row("scene spread (SD, steps)", lambda s: f"{s['scene_sd_steps']:.1f}")
    row("seed spread (SD, steps)", lambda s: f"{s['seed_sd_steps']:.1f}")
    row("ratio", lambda s: f"{s['spread_ratio']:.2f}")
    c = summary["criteria"]
    size = "n/a" if summary["npz_mb_mean"] is None else f"{summary['npz_mb_mean']:.1f} MB"
    lines += [
        "",
        f"- Success criterion (≥ {MIN_SUCCESS:.0%}): **{'pass' if c['passed_success'] else 'fail'}**",
        f"- Spread criterion (ratio ≥ {MIN_SPREAD_RATIO}): **{'pass' if c['passed_spread'] else 'fail'}**",
        f"- Rollouts where an object slid more than 1 cm while settling: {len(summary['rollouts_with_settle_slide_over_1cm'])}",
        f"- Mean wall time per rollout {summary['wall_s_mean']:.1f} s; mean inference {summary['infer_ms_mean']:.0f} ms "
        f"(compilation off); mean file size {size}",
        "",
        "Figure: `target_position_vs_task_time.png`.",
    ]
    return "\n".join(lines) + "\n"


def write_pilot_report(rollout_dir: Path, out_dir: Path) -> dict:
    """Summarise the pilot records in `rollout_dir`; write the summary, report and figure to `out_dir`."""
    rollout_dir, out_dir = Path(rollout_dir), Path(out_dir)
    rows = load(rollout_dir)
    tasks = sorted({r["task_id"] for r in rows})
    summary = summarize(rows, [p.stat().st_size / 1e6 for p in rollout_dir.glob("*.npz")])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=1))
    plot(rows, tasks, out_dir / "target_position_vs_task_time.png")
    (out_dir / "report.md").write_text(render(summary, tasks))
    return summary
