"""Failure types of libero_object rollouts, and how early the deadline estimators flag each.

Each failed rollout is classified from its recorded object poses (object_pose: world position and quaternion of
every object at every control step). Heights are relative to the object's height at the start of the rollout.

  wrong_object     the target never rises LIFT above its start, another object does (grasped the wrong item)
  no_grasp         no object rises LIFT (missed grasps, objects pushed or knocked over)
  not_released     the target was lifted and is still HELD or more above its start at the step limit (held above
                   the basket or resting on its rim)
  placed_outside   the target was lifted and ends below HELD, outside the basket (dropped or set down beside it)

Thresholds were set from the tier-1 distributions: successful rollouts lift the target 17-28 cm and never lift
another object more than 0.2 cm; failed rollouts split cleanly at 5 cm of lift.

For tier 1 and tier 2 (noise seed 0) the step reports, per type and elapsed time t, the rollouts still running,
the mean P(success) of the two-part estimator, the share flagged as failures (P(success) < 0.5) and the share
flagged as deadline misses (P(meet T = 168) < 0.5). Successful rollouts are listed for comparison (their flag
rate is the false-alarm rate).

  python -m time_probe.analysis.failure_modes data/bulk/rollouts --out results/failure_modes \\
      --cache data/cache/features/bulk --feature-from results/selection/chosen.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import load_dataset
from .deadline import fit_estimators
from .decision import penalty_from
from .selection import read_chosen
from .splits import in_split

LIFT = 0.05  # m
HELD = 0.08  # m
TYPES = ("wrong_object", "no_grasp", "not_released", "placed_outside")
TIMES = (0, 50, 100, 150)
CURVE_T = tuple(range(0, 271, 10))
T_DEADLINE = 168


def classify(meta: dict, pose: np.ndarray) -> str:
    """Failure type of one rollout from its object poses (T+1, n_objects, 7); 'success' if it succeeded."""
    if meta["success"]:
        return "success"
    names = meta["object_names"]
    ti = names.index(meta["target_object"])
    others = [j for j, n in enumerate(names) if j != ti and not n.startswith("basket")]
    rise = pose[:, :, 2].max(0) - pose[0, :, 2]
    if rise[ti] < LIFT:
        return "wrong_object" if others and rise[others].max() >= LIFT else "no_grasp"
    return "not_released" if pose[-1, ti, 2] - pose[0, ti, 2] >= HELD else "placed_outside"


def failure_types(root: Path, rollout_ids) -> np.ndarray:
    out = []
    for rid in rollout_ids:
        meta = json.loads((root / f"{rid}.json").read_text())
        with np.load(root / f"{rid}.npz") as z:
            out.append(classify(meta, z["object_pose"]))
    return np.asarray(out)


def evaluate(root: Path, feature, cache: Path | None, workers: int, penalty: dict) -> dict:
    ds = load_dataset(root, (feature,), cache_dir=cache, workers=workers)
    r = ds.rollouts
    ids = r["rollout_id"].to_numpy(str)
    est = fit_estimators(ds.steps(in_split(r, "fit"), feature), penalty)
    res = {"thresholds_m": {"lift": LIFT, "held": HELD}, "counts": {}, "flags": {}, "curves": {}}
    for split in ("fit", "tier1", "tier2"):
        mask = in_split(r, split)
        kinds = failure_types(root, ids[mask])
        res["counts"][split] = {k: int((kinds == k).sum()) for k in ("success",) + TYPES}
        if split == "fit":
            continue
        kind_of = dict(zip(np.flatnonzero(mask), kinds))
        steps = ds.steps(mask, feature)
        kind = np.array([kind_of[i] for i in steps.rollout])
        p_succ = est.cure.p_success(steps)
        p_meet = est.cure.p_by(steps, T_DEADLINE - steps.t)
        res["flags"][split], res["curves"][split] = {}, {}
        for k in ("success",) + TYPES:
            res["flags"][split][k] = {}
            for t in TIMES:
                m = (kind == k) & (steps.t == t)
                if not m.any():
                    continue
                res["flags"][split][k][str(t)] = {
                    "n": int(m.sum()), "mean_p_success": float(p_succ[m].mean()),
                    "flagged_failure": float((p_succ[m] < 0.5).mean()),
                    "flagged_miss": float((p_meet[m] < 0.5).mean())}
            res["curves"][split][k] = {str(t): float(p_succ[(kind == k) & (steps.t == t)].mean())
                                       for t in CURVE_T if ((kind == k) & (steps.t == t)).sum() >= 3}
        print(split, res["counts"][split], flush=True)
    return res


LABEL = {"success": "succeeded (false alarms)", "wrong_object": "wrong object", "no_grasp": "no grasp",
         "not_released": "not released", "placed_outside": "placed outside basket"}


def render(res: dict) -> str:
    L = ["# Failure types and how early they are flagged", "",
         f"Classified from object poses: lift threshold {100 * LIFT:.0f} cm, held threshold {100 * HELD:.0f} cm "
         "(see the module docstring). Flagged: two-part estimator's P(success) < 0.5, or P(meet T = 168) < 0.5.", "",
         "| split | succeeded | " + " | ".join(LABEL[k] for k in TYPES) + " |", "|---|---|" + "---|" * len(TYPES)]
    for split, c in res["counts"].items():
        n_fail = sum(c[k] for k in TYPES)
        L.append(f"| {split} | {c['success']} | " + " | ".join(
            f"{c[k]} ({100 * c[k] / max(n_fail, 1):.0f}%)" for k in TYPES) + " |")
    L.append("")
    for split, by_kind in res["flags"].items():
        L += [f"## {split}", "", "| outcome | t | running | mean P(success) | flagged as failure | flagged as miss |",
              "|---|---|---|---|---|---|"]
        for k, by_t in by_kind.items():
            for t, m in by_t.items():
                L.append(f"| {LABEL[k]} | {t} | {m['n']} | {m['mean_p_success']:.2f} | "
                         f"{100 * m['flagged_failure']:.0f}% | {100 * m['flagged_miss']:.0f}% |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--feature-from", type=Path, required=True)
    ap.add_argument("--penalty-from", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    res = evaluate(a.root, read_chosen(a.feature_from), a.cache, a.workers, penalty_from(a.penalty_from))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "failure_modes.json").write_text(json.dumps(res, indent=1))
    (a.out / "failure_modes.md").write_text(render(res), encoding="utf-8")
    print(a.out / "failure_modes.md")


if __name__ == "__main__":
    main()
