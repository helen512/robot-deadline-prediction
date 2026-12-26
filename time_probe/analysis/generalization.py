"""Does the STL deadline probe generalize to LIBERO suites it was not trained on? (deadline.py)

Data: the bulk rollouts (libero_object fit split; libero_spatial and libero_10 stock init states 0-19)
and the multisuite rollouts (manifest.MULTISUITE_INITS: more stock init states of libero_spatial,
libero_goal and libero_10). For each of those three suites, init states 0-19 are its test scenes and
20+ its training scenes.

Suites have different step limits (280, 300, 520), so time is measured as a fraction of the suite's
step limit and rescaled to the probes' 280-step frame: t' = t * 280 / limit. A deadline is then the
same fraction of every suite's limit: T' = 168 is 60% of the limit (the RoboCasa rule in
STL_formulation), i.e. 168 real steps on libero_object and libero_spatial, 180 on libero_goal and
312 on libero_10.

For each held-out suite S, three training sets:

  object_only   libero_object fit split (what deadline.py trains on)
  leave_out_S   libero_object fit + the training scenes of the two other suites
  with_S        libero_object fit + the training scenes of all three suites (S's own training
                scenes included: the reference for how much seeing the suite helps)

scored on S's test scenes, at t' = 0 and at 25% of the step limit.

With the perturbed_suites records (manifest set `perturbed_suites`: one object moved per scene, scenes
1000-1029 for training and 1030-1039 for testing), two more training sets are added and every training
set is also scored on S's perturbed test scenes (`results_perturbed` in the output; the stock-scene
results stay under `results`):

  with_perturbed        libero_object fit + S's perturbed training scenes
  leave_out_perturbed   libero_object fit + the perturbed training scenes of the two other suites

  python -m time_probe.analysis.generalization data/bulk/rollouts data/multisuite/rollouts \\
      [--perturbed data/perturbed_suites/rollouts] --out results/generalization \\
      --feature-from results/selection/chosen.json \\
      --cache data/cache/features/bulk data/cache/features/multisuite [data/cache/features/perturbed]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..manifest import N_SUITE_TRAIN, PERTURBED_SCENE_BASE
from .dataset import Steps, load_dataset
from .deadline import CV_PENALTY, bootstrap_scores, fit_estimators
from .selection import read_chosen
from .splits import in_split
from .survival import STEP_LIMIT, deadline_labels

SUITES = ("libero_spatial", "libero_goal", "libero_10")
SUITE_CODE = {"libero_object": 0, "libero_spatial": 1, "libero_goal": 2, "libero_10": 3}
N_TEST_INITS = 20
DEADLINE_FRAC = 0.6
TIME_FRACS = (0.0, 0.25)


@dataclass
class Pool:
    """Inference steps of several suites in the 280-step frame, with per-row suite, step limit and
    real elapsed time; task ids are made unique across suites (suite code * 100 + task)."""

    steps: Steps
    suite: np.ndarray
    limit: np.ndarray
    t_real: np.ndarray

    def subset(self, mask) -> "Pool":
        return Pool(self.steps.subset(mask), self.suite[mask], self.limit[mask], self.t_real[mask])

    @staticmethod
    def concat(pools: list["Pool"]) -> "Pool":
        offset, parts = 0, []
        for p in pools:
            s = p.steps
            parts.append(Steps(X=s.X, rollout=s.rollout + offset, task_id=s.task_id, scene_id=s.scene_id, t=s.t,
                               task_time=s.task_time, remaining=s.remaining))
            offset += int(s.rollout.max()) + 1 if len(s.rollout) else 0
        cat = {k: np.concatenate([getattr(q, k) for q in parts]) for k in ("X", "rollout", "task_id", "scene_id",
                                                                         "t", "task_time", "remaining")}
        extra = (np.concatenate([getattr(p, k) for p in pools]) for k in ("suite", "limit", "t_real"))
        return Pool(Steps(**cat), *extra)


def _limits(root: Path, rollout_ids: np.ndarray) -> np.ndarray:
    lim = {}
    for rid in rollout_ids:
        lim[rid] = json.loads((root / f"{rid}.json").read_text())["max_steps"]
    return np.array([lim[r] for r in rollout_ids], dtype=float)


def load_pool(root: Path, mask_fn, feature, cache: Path | None, workers: int) -> Pool:
    ds = load_dataset(root, (feature,), cache_dir=cache, workers=workers)
    r = ds.rollouts
    s = ds.steps(np.asarray(mask_fn(r), dtype=bool), feature)
    suite = r["suite"].to_numpy(str)[s.rollout]
    limit = _limits(root, r["rollout_id"].to_numpy(str))[s.rollout]
    f = STEP_LIMIT / limit
    scaled = Steps(X=s.X, rollout=s.rollout, task_id=np.array([SUITE_CODE[x] for x in suite]) * 100 + s.task_id,
                   scene_id=s.scene_id, t=s.t * f, task_time=s.task_time * f, remaining=s.remaining * f)
    return Pool(scaled, suite, limit, s.t.copy())


def _at(pool: Pool, frac: float) -> Pool:
    """Rows at the inference step nearest `frac` of the step limit (inference every 10 real steps)."""
    target = np.round(frac * pool.limit / 10) * 10
    return pool.subset(pool.t_real == target)


def _scores(models, test: Pool, T: float, n_boot: int, seed: int) -> dict:
    """P(success) at t' = 0 and the deadline probability at each of TIME_FRACS, on one test pool."""
    res = {}
    t0 = _at(test, 0.0).steps
    succ = ~np.isnan(t0.task_time)
    res["p_success_t0"] = {k: bootstrap_scores(f(t0), succ, t0.task_id, n_boot, seed)
                           for k, f in models.p_success.items()}
    for frac in TIME_FRACS:
        rows = _at(test, frac).steps
        if len(rows) < 10:
            continue
        y = deadline_labels(rows, T)
        res[f"deadline_t{int(frac * 100)}pct"] = {
            k: bootstrap_scores(f(rows, T - rows.t), y, rows.task_id, n_boot, seed) for k, f in models.p_by.items()}
    return res


def _counts(train: Pool, test: Pool) -> dict:
    return {"train_rollouts": int(len(np.unique(train.steps.rollout))),
            "test_rollouts": int(len(np.unique(test.steps.rollout))),
            "test_success_rate": float(np.mean(~np.isnan(_at(test, 0.0).steps.task_time)))}


def evaluate(bulk: Path, multi: Path, feature, caches, workers: int, n_boot: int, seed: int,
             perturbed: Path | None = None) -> dict:
    c_bulk, c_multi, c_pert = (list(caches or []) + [None, None, None])[:3]
    obj_fit = load_pool(bulk, lambda r: in_split(r, "fit"), feature, c_bulk, workers)
    t3 = load_pool(bulk, lambda r: in_split(r, "tier3"), feature, c_bulk, workers)
    ms = load_pool(multi, lambda r: np.ones(len(r), bool), feature, c_multi, workers)
    other = Pool.concat([t3, ms])
    train_of = {s: other.subset((other.suite == s) & (other.steps.scene_id >= N_TEST_INITS)) for s in SUITES}
    test_of = {s: other.subset((other.suite == s) & (other.steps.scene_id < N_TEST_INITS)) for s in SUITES}

    T = DEADLINE_FRAC * STEP_LIMIT
    out = {"deadline_frac": DEADLINE_FRAC, "n": {s: _counts(train_of[s], test_of[s]) for s in SUITES}, "results": {}}
    out["n"]["libero_object_fit"] = int(len(np.unique(obj_fit.steps.rollout)))

    conditions = {"object_only": lambda s: [obj_fit],
                  "leave_out": lambda s: [obj_fit] + [train_of[o] for o in SUITES if o != s],
                  "with_suite": lambda s: [obj_fit] + [train_of[o] for o in SUITES]}
    ptest_of = {}
    if perturbed is not None:
        pert = load_pool(perturbed, lambda r: np.ones(len(r), bool), feature, c_pert, workers)
        first_test = PERTURBED_SCENE_BASE + N_SUITE_TRAIN
        ptrain_of = {s: pert.subset((pert.suite == s) & (pert.steps.scene_id < first_test)) for s in SUITES}
        ptest_of = {s: pert.subset((pert.suite == s) & (pert.steps.scene_id >= first_test)) for s in SUITES}
        conditions["with_perturbed"] = lambda s: [obj_fit, ptrain_of[s]]
        conditions["leave_out_perturbed"] = lambda s: [obj_fit] + [ptrain_of[o] for o in SUITES if o != s]
        out["n_perturbed"] = {s: _counts(ptrain_of[s], ptest_of[s]) for s in SUITES}
        out["results_perturbed"] = {}

    for s in SUITES:
        out["results"][s] = {}
        if ptest_of:
            out["results_perturbed"][s] = {}
        for cname, parts in conditions.items():
            models = fit_estimators(Pool.concat(parts(s)).steps, CV_PENALTY)
            out["results"][s][cname] = _scores(models, test_of[s], T, n_boot, seed)
            if ptest_of:
                out["results_perturbed"][s][cname] = _scores(models, ptest_of[s], T, n_boot, seed)
            print(f"{s} {cname}: done", flush=True)
    return out


def _render_block(L: list, title: str, results: dict) -> None:
    for s in SUITES:
        L += [f"## {s} (held out), {title}", "",
              "| training set | case | predictor | AUROC | accuracy (majority) | misses caught | balanced acc. "
              "| Brier (base) | ECE |",
              "|---|---|---|---|---|---|---|---|---|"]
        for cname, cases in results[s].items():
            for case, ms in cases.items():
                for k, m in ms.items():
                    v = {key: m[key]["value"] for key in m if key != "n"}
                    lo, hi = m["auroc"]["ci"]
                    bal = (v["recall"] + v["miss_recall"]) / 2
                    L.append(f"| {cname} | {case} | {k} | {v['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | "
                             f"{v['accuracy']:.0%} ({v['base_accuracy']:.0%}) | {v['miss_recall']:.0%} | {bal:.0%} | "
                             f"{v['brier']:.3f} ({v['base_brier']:.3f}) | {v['ece']:.3f} |")
        L.append("")


def render(res: dict) -> str:
    L = ["# Generalization across LIBERO suites", "",
         f"Deadline: F[0,T] success with T = {res['deadline_frac']:.0%} of each suite's step limit. "
         "Time in fractions of the step limit. A run is called a miss when the predicted probability of meeting T "
         "is below 50%; balanced accuracy is the mean of misses caught and meets called right. 95% intervals "
         "resample rollouts within task.", "",
         "| suite | scenes | train rollouts | test rollouts | test success rate |", "|---|---|---|---|---|"]
    for key, label in (("n", "stock"), ("n_perturbed", "perturbed")):
        for s in SUITES:
            if key in res:
                n = res[key][s]
                L.append(f"| {s} | {label} | {n['train_rollouts']} | {n['test_rollouts']} | "
                         f"{n['test_success_rate']:.2f} |")
    L += ["", f"libero_object fit split: {res['n']['libero_object_fit']} rollouts.", ""]
    _render_block(L, "stock test scenes", res["results"])
    if "results_perturbed" in res:
        _render_block(L, "perturbed test scenes", res["results_perturbed"])
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bulk", type=Path)
    ap.add_argument("multi", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--perturbed", type=Path, default=None, help="directory of the perturbed_suites records")
    ap.add_argument("--cache", type=Path, nargs="*", default=None,
                    help="feature caches: bulk, then multisuite, then perturbed")
    ap.add_argument("--feature-from", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    res = evaluate(a.bulk, a.multi, read_chosen(a.feature_from), a.cache, a.workers, a.n_boot, a.seed,
                   perturbed=a.perturbed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "generalization.json").write_text(json.dumps(res, indent=1))
    (a.out / "generalization.md").write_text(render(res), encoding="utf-8")


if __name__ == "__main__":
    main()
