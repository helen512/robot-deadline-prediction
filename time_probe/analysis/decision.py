"""Abort and retry: using the deadline probability to decide when to give up on an attempt.

A job must be completed within a budget of D control steps, counting every attempt and a reset of R steps
after each abort. During an attempt the robot is queried every 10 steps; at each inference step t >= DECIDE_FROM a
decision rule may abort the attempt, after which the scene is reset and a new attempt starts. The last available
attempt is never aborted. An attempt that fails on its own ends at the step limit L and is followed by a retry if
budget remains.

The replay is exact: until an abort the policy behaves as it would without the rule, and a retry is a new rollout of
the same scene from its reset state with a new noise seed, which is what the extra-seed records are (noise seeds 0-4
of the first 20 tier-1 scenes of each training task and the first 20 tier-2 scenes of each held-out task). Seeds
are taken in each of the five cyclic orders, so every seed is the first attempt once.

Rules (each decides with the information available at step t of the current attempt):

  never        never abort (retry only after a failure at the step limit)
  timeout      abort when the attempt has not succeeded by step c
  two-part     abort when continuing is less likely to finish in time than starting again:
               P(continue) < theta * P(fresh attempt), both from the two-part estimator
  hazard       the same with the hazard estimator
  success-only the same with the success-only time probe, which ignores failure

P(continue) is the attempt's current P(success within the remaining budget). P(fresh attempt) is the attempt's
own prediction at t = 0, evaluated at the budget a new attempt would have after the reset: every seed of a scene
starts from the same observation, so the t = 0 prediction of a retry is known. With no budget left for a retry,
P(fresh attempt) is 0 and the rule never aborts.
  oracle       abort at the first decision point exactly when the attempt would not succeed in the remaining budget

The remaining budget of an attempt that started at elapsed job time e is x = min(L, D - e) - t steps, so the
probability asked of an estimator changes with e: one predicted distribution answers every x.

theta and c are chosen per held-out training task by maximizing completion on the other six tasks (leave one task
out); on the held-out tasks (tier 2) they are chosen on all tier-1 scenes. Intervals resample scenes within task,
paired across rules.

  python -m time_probe.analysis.decision data/bulk/rollouts --out results/decision \\
      --cache data/cache/features/bulk --feature-from results/selection/chosen.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dataset import load_dataset
from .deadline import CV_PENALTY, fit_estimators
from .selection import read_chosen
from .splits import in_split

STEP_LIMIT = 280
BUDGETS = (280, 336, 420)  # 1.0, 1.2 and 1.5 step limits; 280 is the main budget
MAIN_BUDGET = 280
RESET = 20  # control steps (1 s) to reset the scene after an abort
RESETS = (0, 20, 60)
DECIDE_FROM = 10  # at t = 0 every seed of a scene gives the same activations, so no decision is made there
GRID = np.arange(0, STEP_LIMIT + 1, 10, dtype=float)  # remaining-step grid on which each P(success within x) is stored
THETAS = np.round(np.arange(0.1, 1.501, 0.1), 2)
TIMEOUTS = tuple(range(20, STEP_LIMIT + 1, 10))
PREDICTORS = {"two-part": "cure_probe", "hazard": "survival_probe", "success-only": "softmax_only"}
N_BOOT = 1000


@dataclass
class Attempt:
    t: np.ndarray  # inference steps
    cdf: dict  # rule -> (len(t), len(GRID)) P(success within x more steps) at each inference step
    tau: float  # success time, inf if the attempt failed


@dataclass
class Scene:
    task: int
    tier: str
    attempts: list  # by noise seed


def _cap(D: int, e: float) -> float:
    return min(STEP_LIMIT, D - e)


def run_scene(scene: Scene, order: list, D: int, reset: int, rule: str, param: float | None) -> tuple[bool, float, int, int]:
    """Replay one ordering of a scene's attempts. Returns (completed, job time used, aborts, false aborts); a
    false abort stops an attempt that would have succeeded within its remaining budget."""
    e, aborts, false_aborts = 0.0, 0, 0
    for k, i in enumerate(order):
        a = scene.attempts[i]
        cap = _cap(D, e)
        if cap <= 0:
            break
        stop = None
        if k < len(order) - 1 and rule != "never":
            for j, t in enumerate(a.t):
                if t < DECIDE_FROM:
                    continue
                if t >= cap or a.tau <= t:
                    break
                if rule == "oracle":
                    if a.tau > cap:
                        stop = t
                    break
                if rule == "timeout":
                    if t >= param:
                        stop = t
                        break
                    continue
                left = cap - t - reset  # budget of a retry started now
                fresh = np.interp(min(STEP_LIMIT, left), GRID, a.cdf[rule][0]) if left > 0 else 0.0
                if np.interp(cap - t, GRID, a.cdf[rule][j]) < param * fresh:
                    stop = t
                    break
        if stop is None:
            if a.tau <= cap:
                return True, e + a.tau, aborts, false_aborts
            e += cap + reset
            continue
        aborts += 1
        false_aborts += int(a.tau <= cap)
        e += stop + reset
    return False, float(D), aborts, false_aborts


def orders(n: int) -> list[list[int]]:
    return [[(s + k) % n for k in range(n)] for s in range(n)]


def score(scenes: list, D: int, reset: int, rule: str, param) -> dict:
    """Per scene, the mean over orderings of each outcome; `param` may differ by task (dict task -> value)."""
    out = {k: [] for k in ("completed", "time", "aborts", "false_aborts")}
    for sc in scenes:
        p = param[sc.task] if isinstance(param, dict) else param
        res = np.array([run_scene(sc, o, D, reset, rule, p) for o in orders(len(sc.attempts))], dtype=float)
        for k, v in zip(out, res.mean(0)):
            out[k].append(v)
    return {k: np.asarray(v) for k, v in out.items()}


def _grid_of(rule: str) -> tuple:
    return (None,) if rule in ("never", "oracle") else (TIMEOUTS if rule == "timeout" else THETAS)


def table(scenes: list, D: int, reset: int, rule: str) -> dict:
    """Every parameter value of a rule, scored once on every scene: param -> per-scene outcome arrays."""
    return {p: score(scenes, D, reset, rule, p) for p in _grid_of(rule)}


def choose(tab: dict, rows: np.ndarray):
    """The parameter with the highest completion rate on `rows` (ties: shortest mean job time)."""
    return max(tab, key=lambda p: (tab[p]["completed"][rows].mean(), -tab[p]["time"][rows].mean()))


def boot_diff(a: np.ndarray, b: np.ndarray, strata: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    d = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        d.append(a[idx].mean() - b[idx].mean())
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


RULES = ("never", "timeout", "success-only", "hazard", "two-part", "oracle")


def evaluate_tier(scenes: list, D: int, reset: int, pool=None) -> dict:
    """Thresholds chosen leaving each task out, or, with `pool`, on the pool's scenes for every task."""
    strata = np.array([s.task for s in scenes])
    res, raw = {}, {}
    for rule in RULES:
        tab = table(scenes, D, reset, rule)
        if rule in ("never", "oracle"):
            s, params = tab[None], None
        else:
            if pool is not None:
                ptab = table(pool, D, reset, rule)
                best = choose(ptab, np.arange(len(pool)))
                params = {int(t): best for t in np.unique(strata)}
            else:
                params = {int(t): choose(tab, strata != t) for t in np.unique(strata)}
            s = {k: np.array([tab[params[int(t)]][k][i] for i, t in enumerate(strata)])
                 for k in ("completed", "time", "aborts", "false_aborts")}
        raw[rule] = s
        res[rule] = {"completed": float(s["completed"].mean()), "time": float(s["time"].mean()),
                     "aborts": float(s["aborts"].mean()), "false_aborts": float(s["false_aborts"].mean()),
                     "params": params}
    for rule in RULES:
        res[rule]["minus_never"] = boot_diff(raw[rule]["completed"], raw["never"]["completed"], strata)
        res[rule]["minus_timeout"] = boot_diff(raw[rule]["completed"], raw["timeout"]["completed"], strata)
    return res


def curves(scenes: list, D: int, reset: int) -> dict:
    """Completion rate against theta (predictors) and c (timeout), on the given scenes, one value for all tasks."""
    out = {}
    for rule in ("timeout",) + tuple(PREDICTORS):
        out[rule] = {str(p): float(score(scenes, D, reset, rule, p)["completed"].mean()) for p in _grid_of(rule)}
    return out


def build_scenes(root: Path, feature, cache: Path | None, workers: int, penalty: dict) -> dict:
    ds = load_dataset(root, (feature,), cache_dir=cache, workers=workers)
    r = ds.rollouts
    est = fit_estimators(ds.steps(in_split(r, "fit"), feature), penalty)
    split = r["split"].to_numpy(str)
    seed = r["noise_seed"].to_numpy()
    h10 = r["execution_horizon"].to_numpy() == 10
    key = list(zip(split, r["task_id"].to_numpy(), r["scene_id"].to_numpy()))
    with_seeds = {k for k, s, h in zip(key, seed, h10) if s > 0 and h}
    mask = np.array([k in with_seeds and h for k, h in zip(key, h10)])
    steps = ds.steps(mask, feature)
    cdf = {}
    for rule, name in PREDICTORS.items():
        cdf[rule] = np.stack([est.p_by[name](steps, x) for x in GRID], 1)
    scenes = {}
    for row in np.unique(steps.rollout):
        m = steps.rollout == row
        tt = steps.task_time[m][0]
        att = Attempt(t=steps.t[m], cdf={k: v[m] for k, v in cdf.items()}, tau=np.inf if np.isnan(tt) else float(tt))
        k = key[row]
        scenes.setdefault(k, {})[int(seed[row])] = att
    out = {"tier1": [], "tier2": []}
    for (sp, task, _), atts in sorted(scenes.items()):
        if sp in out and len(atts) >= 2:
            out[sp].append(Scene(task=int(task), tier=sp, attempts=[atts[s] for s in sorted(atts)]))
    return out


def evaluate(root: Path, feature, cache: Path | None, workers: int, penalty: dict) -> dict:
    sc = build_scenes(root, feature, cache, workers, penalty)
    res = {"n_scenes": {k: len(v) for k, v in sc.items()},
           "n_attempts": {k: int(sum(len(s.attempts) for s in v)) for k, v in sc.items()},
           "single_attempt_success": {k: float(np.mean([np.isfinite(a.tau) for s in v for a in s.attempts]))
                                      for k, v in sc.items()},
           "reset": RESET, "decide_from": DECIDE_FROM, "budgets": {}, "resets": {}, "curves": {}}
    for D in BUDGETS:
        res["budgets"][str(D)] = {"tier1": evaluate_tier(sc["tier1"], D, RESET),
                                  "tier2": evaluate_tier(sc["tier2"], D, RESET, pool=sc["tier1"])}
        print("budget", D, "done", flush=True)
    for R in RESETS:
        if R != RESET:
            res["resets"][str(R)] = {"tier1": evaluate_tier(sc["tier1"], MAIN_BUDGET, R)}
    res["curves"]["tier1"] = curves(sc["tier1"], MAIN_BUDGET, RESET)
    return res


LABEL = {"never": "never abort", "timeout": "fixed timeout", "success-only": "success-only probe",
         "hazard": "hazard estimator", "two-part": "two-part estimator", "oracle": "oracle"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ci(c) -> str:
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


def render(res: dict) -> str:
    L = ["# Abort and retry with the deadline probability", "",
         f"Scenes with repeated seeds: tier 1 {res['n_scenes']['tier1']} ({res['n_attempts']['tier1']} recorded "
         f"attempts, {_pct(res['single_attempt_success']['tier1'])} succeed within the step limit), tier 2 "
         f"{res['n_scenes']['tier2']} ({res['n_attempts']['tier2']} attempts, "
         f"{_pct(res['single_attempt_success']['tier2'])}). Reset cost {res['reset']} control steps; decisions from "
         f"t = {res['decide_from']}. Completed: share of jobs finished within the budget D, averaged over the five "
         "orderings of each scene's seeds. Differences in percentage points with 95% intervals resampling scenes "
         "within task. Thresholds and timeouts chosen leaving the task out (tier 1) or on tier 1 (tier 2).", ""]
    for D, by_tier in res["budgets"].items():
        for tier, rows in by_tier.items():
            L += [f"## Budget D = {D} control steps, {tier}", "",
                  "| rule | completed | minus never | minus timeout | mean job time | aborts per job | false aborts per job | parameter |",
                  "|---|---|---|---|---|---|---|---|"]
            for rule, m in rows.items():
                p = m["params"]
                ptxt = "" if p is None else ", ".join(sorted({str(v) for v in p.values()}))
                L.append(f"| {LABEL[rule]} | {_pct(m['completed'])} | {_ci(m['minus_never'])} | "
                         f"{_ci(m['minus_timeout'])} | {m['time']:.0f} | {m['aborts']:.2f} | {m['false_aborts']:.2f} | {ptxt} |")
            L.append("")
    for R, by_tier in res["resets"].items():
        L += [f"## Reset cost {R} steps, budget {MAIN_BUDGET}, tier1", "", "| rule | completed | minus never | minus timeout |",
              "|---|---|---|---|"]
        for rule, m in by_tier["tier1"].items():
            L.append(f"| {LABEL[rule]} | {_pct(m['completed'])} | {_ci(m['minus_never'])} | {_ci(m['minus_timeout'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def penalty_from(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return CV_PENALTY
    return json.loads(Path(path).read_text())["penalties"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--feature-from", type=Path, required=True)
    ap.add_argument("--penalty-from", type=Path, default=None,
                    help="deadline.json whose cross-validated penalties to use (default: deadline.CV_PENALTY)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    res = evaluate(a.root, read_chosen(a.feature_from), a.cache, a.workers, penalty_from(a.penalty_from))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "decision.json").write_text(json.dumps(res, indent=1, default=str))
    (a.out / "decision.md").write_text(render(res), encoding="utf-8")
    print(a.out / "decision.md")


if __name__ == "__main__":
    main()
