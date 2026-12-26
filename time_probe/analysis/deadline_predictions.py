"""Per-row predictions of the deadline probes, for figures (deadline.py writes only the scores).

Fits the probes once on the libero_object fit split (failed rollouts included), with the penalties that
cross-validation chose in deadline.py (deadline.CV_PENALTY), and writes for tier 1 and tier 2, at every inference
step up to t = 150: the probability of meeting each deadline in DEADLINES, P(success), the label, and the rollout,
task and elapsed time of each row.

  python -m time_probe.analysis.deadline_predictions data/bulk/rollouts --out results/deadline/predictions.npz \\
      --cache data/cache/features/bulk --feature-from results/selection/chosen.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .dataset import load_dataset
from .deadline import CV_PENALTY, DEADLINES, fit_estimators
from .selection import read_chosen
from .splits import in_split
from .survival import deadline_labels

T_MAX = 150
# array name in the npz -> key in Estimators.p_by
SAVED = {"cure": "cure_probe", "survival": "survival_probe", "softmax_only": "softmax_only", "task_rate": "task_rate"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--feature-from", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    feature = read_chosen(a.feature_from)
    ds = load_dataset(a.root, (feature,), cache_dir=a.cache, workers=a.workers)
    r = ds.rollouts
    est = fit_estimators(ds.steps(in_split(r, "fit"), feature), CV_PENALTY)
    out = {}
    for name in ("tier1", "tier2"):
        s = ds.steps(in_split(r, name), feature)
        s = s.subset(s.t <= T_MAX)
        out.update({f"{name}_rollout": s.rollout, f"{name}_task": s.task_id, f"{name}_t": s.t,
                    f"{name}_task_time": s.task_time, f"{name}_p_success_cure": est.cure.p_success(s),
                    f"{name}_p_success_survival": est.survival.p_success(s)})
        for T in DEADLINES:
            out[f"{name}_y_T{T}"] = deadline_labels(s, T)
            for short, key in SAVED.items():
                out[f"{name}_{short}_T{T}"] = est.p_by[key](s, T - s.t)
        print(name, len(s), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
