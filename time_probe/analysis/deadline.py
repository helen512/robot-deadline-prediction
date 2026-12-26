"""Predicting the STL deadline formula F[0,T] success from π0.5's activations (survival.py probes).

For each evaluation set, deadline T and elapsed time t, every rollout still running at t gets a
probability that it succeeds by control step T, and the label says whether it did (a failed rollout
did not). Scored with `survival.deadline_metrics`, with 95% intervals from resampling rollouts
within task. Predictors:

  survival_probe   linear discrete-time hazard model, failed rollouts censored (survival.py)
  cure_probe       P(success) x P(time | success), mixture-cure (survival.py)
  softmax_only     the softmax probe fitted on successful rollouts only, as in distribution.py:
                   P(remaining <= T - t | success), which ignores failure
  task_rate        share of the task's fit rollouts, still running at the same t, that met T
                   (the overall share for a task not in the fit split)

All probes are fitted on the fit split (failed rollouts included where the probe uses them).
Also: calibration of P(success) at t = 0, and a sweep of T at t = 0.

  python -m time_probe.analysis.deadline data/bulk/rollouts --out results/deadline \\
      --cache data/cache/features/bulk --feature-from results/selection/chosen.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from .dataset import Steps, load_dataset
from .distribution import SoftmaxBinProbe
from .selection import read_chosen
from .splits import in_split
from .survival import CureProbe, SurvivalProbe, deadline_labels, deadline_metrics

DEADLINES = (168, 180)  # 60% of the 280-step limit (RoboCasa rule); 9 s (STL_formulation LIBERO spec)
TIMES = (0, 50, 100)  # elapsed control steps at which the prediction is made
SWEEP = tuple(range(100, 281, 20))
SCORED = ("auroc", "brier", "base_brier", "log_loss", "base_log_loss", "ece", "accuracy", "base_accuracy",
          "precision", "recall", "miss_recall", "share_yes")


class TaskRate:
    name = "task_rate"

    def fit(self, steps: Steps) -> "TaskRate":
        self.steps = steps
        return self

    def p_by(self, steps: Steps, x) -> np.ndarray:
        """Share of fit rows at the same task and elapsed time whose rollout succeeded within x more
        steps; falls back to the same elapsed time over all tasks, then to all rows."""
        x = np.broadcast_to(np.asarray(x, dtype=float), (len(steps),))
        f = self.steps
        rem = np.nan_to_num(f.remaining, nan=np.inf)
        out = np.empty(len(steps))
        for i, (k, t, xi) in enumerate(zip(steps.task_id, steps.t, x)):
            for mask in ((f.task_id == k) & (f.t == t), f.t == t, np.ones(len(f), bool)):
                if mask.any():
                    out[i] = float((rem[mask] <= xi).mean())
                    break
        return out

    def p_success(self, steps: Steps) -> np.ndarray:
        return self.p_by(steps, 1e9)


def _sets(rollouts) -> dict[str, np.ndarray]:
    suite = rollouts["suite"].to_numpy(str)
    t3 = in_split(rollouts, "tier3")
    return {
        "tier1": in_split(rollouts, "tier1"),
        "tier2": in_split(rollouts, "tier2"),
        "tier3_libero_spatial": t3 & (suite == "libero_spatial"),
        "tier3_libero_10": t3 & (suite == "libero_10"),
    }


def bootstrap_scores(p, y, strata, n_boot, seed) -> dict[str, dict]:
    """Point values and 95% intervals of deadline_metrics, resampling rows within each stratum (task)."""
    point = deadline_metrics(p, y)
    rng = np.random.default_rng(seed)
    by_stratum = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    reps = {k: [] for k in SCORED}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in by_stratum])
        m = deadline_metrics(p[idx], y[idx])
        for k in SCORED:
            reps[k].append(m[k])
    out = {"n": point["n"]}
    for k in SCORED:
        r = np.asarray(reps[k], dtype=float)
        r = r[~np.isnan(r)]
        ci = [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))] if len(r) else [float("nan")] * 2
        out[k] = {"value": point[k], "ci": ci}
    return out


def softmax_p_by(probe: SoftmaxBinProbe, steps: Steps, x) -> np.ndarray:
    """P(remaining <= x | success) from the success-only softmax probe (ignores failure)."""
    dist = probe.predict_distribution(steps)
    x = np.broadcast_to(np.asarray(x, dtype=float), (len(dist),))
    return np.array([np.interp(xi, k, c) for xi, k, c in zip(x, dist.knots, dist.cdf)])


# L2 penalties selected by 5-fold cross-validation on the libero_object fit split. Cross-validation picks the same
# values with the chosen layer-10 agentview feature and with the earlier one (layers 5+11+17, wrist pool); every
# downstream step (deadline --fixed-penalty, generalization, decision, failure_modes) reuses them.
# Passed as `penalty` to fit_estimators to refit with them and no cross-validation (one fit per probe instead of 31).
CV_PENALTY = {"survival_probe": 0.1, "cure_success_head": 0.01, "softmax": 0.01}


@dataclass
class Estimators:
    """The fitted predictors of deadline satisfaction, and P(success) for those that model failure."""

    survival: SurvivalProbe
    cure: CureProbe
    softmax: SoftmaxBinProbe
    task_rate: TaskRate

    @property
    def p_by(self) -> dict:
        """name -> f(steps, x) = P(remaining <= x), the probability of meeting a deadline x steps ahead."""
        return {"survival_probe": self.survival.p_by, "cure_probe": self.cure.p_by,
                "task_rate": self.task_rate.p_by, "softmax_only": partial(softmax_p_by, self.softmax)}

    @property
    def p_success(self) -> dict:
        return {"survival_probe": self.survival.p_success, "cure_probe": self.cure.p_success,
                "task_rate": self.task_rate.p_success}

    @property
    def penalties(self) -> dict:
        return {"survival_probe": self.survival.penalty, "cure_success_head": self.cure.head.penalty,
                "softmax": self.softmax.penalty}


def fit_estimators(train: Steps, penalty: dict | None = None) -> Estimators:
    """Fit every predictor on `train` (failed rollouts included; the softmax probe sees successes only).
    With `penalty` (keys as in CV_PENALTY) each probe uses that L2 penalty without cross-validation."""
    cv = {} if penalty is None else {"n_folds": 0}

    def pen(key):
        return {} if penalty is None else {"penalties": (penalty[key],)}

    softmax = SoftmaxBinProbe(**pen("softmax"), **cv).fit(train.subset(~np.isnan(train.task_time)))
    return Estimators(
        survival=SurvivalProbe(**pen("survival_probe"), **cv).fit(train),
        cure=CureProbe(**pen("cure_success_head"), **cv, timing=softmax).fit(train),
        softmax=softmax,
        task_rate=TaskRate().fit(train),
    )


def evaluate(root: Path, feature, cache_dir: Path | None, workers: int, n_boot: int, seed: int,
             penalty: dict | None = None) -> dict:
    """`penalty` (keys as in CV_PENALTY) skips cross-validation and fits every probe with those penalties."""
    ds = load_dataset(root, (feature,), cache_dir=cache_dir, workers=workers)
    r = ds.rollouts
    fit = ds.steps(in_split(r, "fit"), feature)
    est = fit_estimators(fit, penalty)
    p_by = est.p_by

    out = {"fit": {"n_rollouts": int(in_split(r, "fit").sum()), "n_steps": len(fit),
                   "success_rate": float(np.mean(~np.isnan(fit.at_t0().task_time)))},
           "penalties": est.penalties, "deadline": {}, "p_success": {}, "sweep": {}}
    for set_name, mask in _sets(r).items():
        if not mask.any():
            continue
        steps = ds.steps(mask, feature)
        t0 = steps.at_t0()
        succ = ~np.isnan(t0.task_time)
        out["p_success"][set_name] = {
            name: bootstrap_scores(f(t0), succ, t0.task_id, n_boot, seed) for name, f in est.p_success.items()
        }
        out["deadline"][set_name] = {}
        for T in DEADLINES:
            for t in TIMES:
                rows = steps.subset(steps.t == t)
                if len(rows) < 10:
                    continue
                y = deadline_labels(rows, T)
                out["deadline"][set_name][f"T{T}_t{t}"] = {
                    name: bootstrap_scores(f(rows, T - rows.t), y, rows.task_id, n_boot, seed)
                    for name, f in p_by.items()
                }
        out["sweep"][set_name] = {}
        for T in SWEEP:
            y = deadline_labels(t0, T)
            out["sweep"][set_name][str(T)] = {
                name: {k: v for k, v in deadline_metrics(f(t0, T - t0.t), y).items() if k in SCORED}
                for name, f in p_by.items()
            }
    return out


def _cell(m: dict, k: str, digits: int = 3) -> str:
    v, (lo, hi) = m[k]["value"], m[k]["ci"]
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def render(res: dict) -> str:
    lines = ["# STL deadline prediction from π0.5 activations", "",
             f"Fit split: {res['fit']['n_rollouts']} rollouts ({res['fit']['success_rate']:.1%} successful), "
             f"{res['fit']['n_steps']} inference steps, failed rollouts included. 95% intervals resample rollouts "
             "within task.", "", "## P(success) at t = 0", "",
             "| set | predictor | n | share succeeded | Brier (base) | AUROC | ECE |", "|---|---|---|---|---|---|---|"]
    for s, ms in res["p_success"].items():
        for name, m in ms.items():
            lines.append(f"| {s} | {name} | {m['n']} | {m['share_yes']['value']:.3f} | "
                         f"{_cell(m, 'brier')} ({m['base_brier']['value']:.3f}) | {_cell(m, 'auroc')} | "
                         f"{_cell(m, 'ece')} |")
    lines += ["", "## Deadline F[0,T] success", "",
              "Rows: rollouts still running at t. Accuracy, precision and recall at threshold 0.5; "
              "miss recall = share of rollouts that missed T flagged as misses.", "",
              "| set | T | t | predictor | n | met | AUROC | Brier (base) | ECE | accuracy (base) | recall "
              "| miss recall |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, cases in res["deadline"].items():
        for key, ms in cases.items():
            T, t = key[1:].split("_t")
            for name, m in ms.items():
                lines.append(
                    f"| {s} | {T} | {t} | {name} | {m['n']} | {m['share_yes']['value']:.2f} | {_cell(m, 'auroc')} | "
                    f"{_cell(m, 'brier')} ({m['base_brier']['value']:.3f}) | {m['ece']['value']:.3f} | "
                    f"{m['accuracy']['value']:.3f} ({m['base_accuracy']['value']:.3f}) | {m['recall']['value']:.3f} | "
                    f"{m['miss_recall']['value']:.3f} |")
    lines += ["", "## Deadline sweep at t = 0 (AUROC / Brier)", ""]
    for s, sweep in res["sweep"].items():
        names = list(next(iter(sweep.values())))
        lines += [f"**{s}**", "", "| T | met | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
        for T, ms in sweep.items():
            share = next(iter(ms.values()))["share_yes"]
            cells = " | ".join(f"{ms[n]['auroc']:.3f} / {ms[n]['brier']:.3f}" for n in names)
            lines.append(f"| {T} | {share:.2f} | {cells} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--feature-from", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed-penalty", action="store_true",
                    help="fit with CV_PENALTY instead of choosing the penalties by cross-validation")
    a = ap.parse_args(argv)
    feature = read_chosen(a.feature_from)
    res = evaluate(a.root, feature, a.cache, a.workers, a.n_boot, a.seed, CV_PENALTY if a.fixed_penalty else None)
    res["penalty_source"] = "fixed (deadline.CV_PENALTY)" if a.fixed_penalty else "cross-validation"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "deadline.json").write_text(json.dumps(res, indent=1))
    (a.out / "deadline.md").write_text(render(res), encoding="utf-8")
    print(render(res))


if __name__ == "__main__":
    main()
