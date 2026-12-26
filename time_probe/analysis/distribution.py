"""Distribution probes of remaining time and their scores (plan: Probes, distribution probe; Evaluation).

Both probes share the point probe's interface (`probes.Predictor`): `fit(steps)` then
`predict(steps)`, which returns the median remaining time. `predict_distribution(steps)` returns a
`RemainingTimeDistribution`, one distribution per inference step.

- `SoftmaxBinProbe`: linear softmax over 28 bins of 10 control steps covering 0 to 280, trained
  on Gaussian-smoothed bin targets, penalty chosen by cross-validation grouped by scene.
- `QuantileProbe` (cross-check): linear quantile regression at fixed levels, with a split-conformal
  correction fitted on the validation scenes passed as `fit(steps, calibration=val_steps)`.

A distribution is a piecewise-linear CDF over remaining time (a histogram with uniform mass inside
each bin for the softmax probe; linear between predicted quantiles for the quantile probe), on
[0, 280]. Scores (`distribution_metrics`): central-interval coverage and width, CRPS (control
steps), NLL (nats, density per control step) and the median's absolute error, at t = 0 and
averaged over each rollout, with confidence intervals from `metrics.evaluate` (scenes resampled
within task). The bins stop at the libero_object step limit, so a rollout whose task time is
above 280 (libero_10) is flagged saturated and left out of the scores.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..manifest import HORIZON
from .dataset import DEFAULT_FEATURE, Dataset, Feature, Steps, describe_feature, load_dataset
from .metrics import LEVEL, N_BOOT, evaluate
from .probes import compared_name, scene_folds, standardizer
from .render import ci_cell, compared_sentence, feature_sentence, interval_sentence
from .splits import success_rates, successful

BIN_WIDTH = 10  # control steps
N_BINS = 28
MAX_REMAINING = BIN_WIDTH * N_BINS  # 280, the libero_object step limit
BIN_EDGES = np.arange(N_BINS + 1, dtype=float) * BIN_WIDTH
# NLL of an outcome the distribution gives no density: log(1 / DENSITY_FLOOR), about 9.2 nats.
DENSITY_FLOOR = 1e-4


@dataclass
class RemainingTimeDistribution:
    """One piecewise-linear CDF per row: `cdf[i, k]` is P(remaining <= knots[i, k]). Knots and CDF
    values are nondecreasing along each row, the CDF runs from 0 to 1; below the first knot the CDF
    is 0 and above the last it is 1."""

    knots: np.ndarray  # (n, K) control steps
    cdf: np.ndarray  # (n, K)

    @classmethod
    def from_bin_probs(cls, probs: np.ndarray) -> "RemainingTimeDistribution":
        probs = np.asarray(probs, dtype=float)
        cdf = np.concatenate([np.zeros((len(probs), 1)), np.cumsum(probs, 1)], 1)
        cdf /= cdf[:, -1:]
        return cls(np.broadcast_to(BIN_EDGES, cdf.shape).copy(), cdf)

    @classmethod
    def from_quantiles(cls, levels, quantiles: np.ndarray) -> "RemainingTimeDistribution":
        """CDF through (0, 0), each (quantile, level) and (280, 1). Quantiles are sorted per row
        (crossing quantiles are rearranged) and clipped to [0, 280]."""
        q = np.clip(np.sort(np.asarray(quantiles, dtype=float), 1), 0.0, MAX_REMAINING)
        n = len(q)
        knots = np.concatenate([np.zeros((n, 1)), q, np.full((n, 1), float(MAX_REMAINING))], 1)
        cdf = np.broadcast_to(np.concatenate([[0.0], np.sort(levels), [1.0]]), knots.shape).copy()
        return cls(knots, cdf)

    def __len__(self) -> int:
        return len(self.knots)

    def quantile(self, q: float) -> np.ndarray:
        if not 0.0 < q < 1.0:
            raise ValueError(f"quantile level must be in (0, 1), got {q}")
        rows = np.arange(len(self))
        j = (self.cdf < q).sum(1)  # first knot with cdf >= q; cdf[:, 0] = 0 < q so j >= 1
        j = np.clip(j, 1, self.cdf.shape[1] - 1)
        f0, f1 = self.cdf[rows, j - 1], self.cdf[rows, j]
        x0, x1 = self.knots[rows, j - 1], self.knots[rows, j]
        frac = np.where(f1 > f0, (q - f0) / np.where(f1 > f0, f1 - f0, 1.0), 1.0)
        return x0 + np.clip(frac, 0.0, 1.0) * (x1 - x0)

    def median(self) -> np.ndarray:
        return self.quantile(0.5)

    def interval(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Central interval holding `level` of the probability."""
        a = (1.0 - level) / 2
        return self.quantile(a), self.quantile(1.0 - a)

    def covers(self, y: np.ndarray, level: float) -> np.ndarray:
        lo, hi = self.interval(level)
        return (lo <= y) & (y <= hi)

    def crps(self, y: np.ndarray) -> np.ndarray:
        """Integral over x of (F(x) - 1[x >= y])^2, exact for the piecewise-linear CDF."""
        y = np.asarray(y, dtype=float)[:, None]
        a, b = self.knots[:, :-1], self.knots[:, 1:]
        f0, f1 = self.cdf[:, :-1], self.cdf[:, 1:]
        c = np.clip(y, a, b)
        width = b - a
        fc = f0 + (f1 - f0) * np.where(width > 0, (c - a) / np.where(width > 0, width, 1.0), 0.0)
        g1, gc = 1.0 - f1, 1.0 - fc
        below = (c - a) * (f0**2 + f0 * fc + fc**2) / 3  # F^2 on [a, c], left of y
        above = (b - c) * (gc**2 + gc * g1 + g1**2) / 3  # (1 - F)^2 on [c, b], right of y
        y = y[:, 0]
        tails = np.maximum(self.knots[:, 0] - y, 0.0) + np.maximum(y - self.knots[:, -1], 0.0)
        return (below + above).sum(1) + tails

    def density(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        rows = np.arange(len(self))
        k = np.clip((self.knots <= y[:, None]).sum(1) - 1, 0, self.knots.shape[1] - 2)
        x0, x1 = self.knots[rows, k], self.knots[rows, k + 1]
        width = x1 - x0
        dens = np.where(width > 0, (self.cdf[rows, k + 1] - self.cdf[rows, k]) / np.where(width > 0, width, 1.0), 0.0)
        inside = (self.knots[:, 0] <= y) & (y <= self.knots[:, -1])
        return np.where(inside, dens, 0.0)

    def nll(self, y: np.ndarray) -> np.ndarray:
        return -np.log(np.maximum(self.density(y), DENSITY_FLOOR))


def saturated(steps: Steps) -> np.ndarray:
    """Rows of rollouts whose task time is above what the bins can represent (task time > 280)."""
    return np.nan_to_num(steps.task_time, nan=0.0) > MAX_REMAINING


class _LinearHead:
    """Shared fitting machinery: standardized features, a linear map fitted by full-batch L-BFGS
    with an L2 penalty on the weights, penalty chosen by cross-validation grouped by scene."""

    penalties: np.ndarray
    n_folds: int
    seed: int
    max_iter: int

    def _setup(self, steps: Steps) -> torch.Tensor:
        X = torch.as_tensor(steps.X, dtype=torch.float64)
        self.mu, self.sd = standardizer(X)
        return (X - self.mu) / self.sd

    def _z(self, steps: Steps) -> torch.Tensor:
        return (torch.as_tensor(steps.X, dtype=torch.float64) - self.mu) / self.sd

    def _select_and_fit(self, Z: torch.Tensor, y: torch.Tensor, steps: Steps) -> None:
        """Pick the penalty with the lowest held-out score (folds grouped by scene), then fit on all rows.
        With n_folds < 2 there is no cross-validation: the single given penalty is used."""
        penalties = np.sort(np.asarray(self.penalties, dtype=float))[::-1]  # strong to weak, for warm starts
        if self.n_folds < 2:
            if len(penalties) != 1:
                raise ValueError("without cross-validation (n_folds < 2) give exactly one penalty")
            self.penalty, self.cv_score = float(penalties[0]), {}
            self.params = self._fit_params(Z, y, self.penalty, None)
            return
        fold = torch.as_tensor(scene_folds(steps, self.n_folds, self.seed))
        score = np.zeros(len(penalties))
        for k in range(self.n_folds):
            held = fold == k
            params = None
            for i, lam in enumerate(penalties):
                params = self._fit_params(Z[~held], y[~held], lam, params)
                score[i] += float(self._heldout_loss(params, Z[held], y[held]).sum())
        best = int(np.argmin(score))
        self.penalty = float(penalties[best])
        self.cv_score = {f"{p:.0e}": s for p, s in zip(penalties, (score / len(y)).tolist())}
        self.params = self._fit_params(Z, y, self.penalty, None)

    def _fit_params(self, Z, y, lam, init):
        W, b = self._init_params(Z, y) if init is None else (init[0].clone(), init[1].clone())
        W.requires_grad_(True)
        b.requires_grad_(True)
        opt = torch.optim.LBFGS(
            [W, b], max_iter=self.max_iter, history_size=20, line_search_fn="strong_wolfe",
            tolerance_grad=1e-9, tolerance_change=1e-12,
        )

        def closure():
            opt.zero_grad()
            loss = self._train_loss(Z @ W + b, y).mean() + lam * (W**2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return W.detach(), b.detach()


PENALTIES = tuple(np.logspace(-5, 0, 6))  # on the squared weights, per mean training loss


class SoftmaxBinProbe(_LinearHead):
    """Distribution probe: a linear softmax over 28 bins of 10 control steps (0 to 280). Each
    training target is a Gaussian of SD `smoothing` control steps around the remaining time,
    integrated over the bins. Cross-validation scores held-out bin NLL."""

    name = "softmax_probe"

    def __init__(self, smoothing: float = 5.0, penalties=PENALTIES, n_folds: int = 5, seed: int = 0,
                 max_iter: int = 300):
        self.smoothing = smoothing
        self.penalties = np.asarray(penalties, dtype=float)
        self.n_folds, self.seed, self.max_iter = n_folds, seed, max_iter

    def fit(self, steps: Steps, calibration: Steps | None = None) -> "SoftmaxBinProbe":
        """`calibration` is ignored: this probe is not recalibrated after fitting."""
        Z = self._setup(steps)
        y = torch.as_tensor(np.clip(steps.remaining, 0.0, MAX_REMAINING - 1e-6), dtype=torch.float64)
        self._select_and_fit(Z, y, steps)
        return self

    def _init_params(self, Z, y):
        return torch.zeros(Z.shape[1], N_BINS, dtype=Z.dtype), torch.zeros(N_BINS, dtype=Z.dtype)

    def _targets(self, y):
        edges = torch.as_tensor(BIN_EDGES, dtype=y.dtype)
        cdf = torch.special.ndtr((edges[None] - y[:, None]) / self.smoothing)
        mass = cdf[:, 1:] - cdf[:, :-1]
        return mass / mass.sum(1, keepdim=True)

    def _train_loss(self, logits, y):
        return -(self._targets(y) * torch.log_softmax(logits, 1)).sum(1)

    def _heldout_loss(self, params, Z, y):
        logp = torch.log_softmax(Z @ params[0] + params[1], 1)
        bins = torch.clamp((y / BIN_WIDTH).long(), 0, N_BINS - 1)
        return -logp[torch.arange(len(y)), bins]

    def predict_distribution(self, steps: Steps) -> RemainingTimeDistribution:
        W, b = self.params
        return RemainingTimeDistribution.from_bin_probs(torch.softmax(self._z(steps) @ W + b, 1).numpy())

    def predict(self, steps: Steps) -> np.ndarray:
        return self.predict_distribution(steps).median()


QUANTILE_LEVELS = (0.025,) + tuple(float(x) for x in np.round(np.arange(0.05, 0.951, 0.05), 3)) + (0.975,)


class QuantileProbe(_LinearHead):
    """Cross-check distribution probe: linear quantile regression of remaining time at
    `QUANTILE_LEVELS`, fitted jointly with a slightly smoothed (Huber) pinball loss on standardized
    features and targets. Cross-validation scores held-out pinball loss.

    With `calibration` steps (the validation scenes), each pair of levels (tau, 1 - tau) is
    widened by the split-conformal correction of conformalized quantile regression: the
    ceil((n + 1)(1 - 2 tau)) / n quantile of max(q_tau - y, y - q_(1-tau)) over the n calibration
    steps is subtracted from q_tau and added to q_(1-tau). The median is left as fitted."""

    name = "quantile_probe"

    def __init__(self, levels=QUANTILE_LEVELS, penalties=PENALTIES, n_folds: int = 5, seed: int = 0,
                 max_iter: int = 300, huber: float = 0.02):
        self.levels = np.asarray(levels, dtype=float)
        if not np.allclose(self.levels, 1 - self.levels[::-1]):
            raise ValueError("quantile levels must be symmetric about 0.5")
        self.penalties = np.asarray(penalties, dtype=float)
        self.n_folds, self.seed, self.max_iter, self.huber = n_folds, seed, max_iter, huber
        self.corrections = np.zeros(len(self.levels))

    def fit(self, steps: Steps, calibration: Steps | None = None) -> "QuantileProbe":
        Z = self._setup(steps)
        y = torch.as_tensor(steps.remaining, dtype=torch.float64)
        self.y_mu, self.y_sd = float(y.mean()), float(y.std())
        self._select_and_fit(Z, (y - self.y_mu) / self.y_sd, steps)
        self.corrections = np.zeros(len(self.levels))
        if calibration is not None and len(calibration):
            self._calibrate(calibration)
        return self

    def _init_params(self, Z, y):
        tau = torch.as_tensor(self.levels, dtype=Z.dtype)
        return torch.zeros(Z.shape[1], len(self.levels), dtype=Z.dtype), torch.quantile(y, tau)

    def _pinball(self, q, y, delta):
        tau = torch.as_tensor(self.levels, dtype=q.dtype)
        r = y[:, None] - q
        weight = torch.where(r < 0, 1 - tau, tau)
        if delta > 0:
            a = r.abs()
            return weight * torch.where(a <= delta, 0.5 * r**2 / delta, a - 0.5 * delta)
        return weight * r.abs()

    def _train_loss(self, q, y):
        return self._pinball(q, y, self.huber).mean(1)

    def _heldout_loss(self, params, Z, y):
        return self._pinball(Z @ params[0] + params[1], y, 0.0).mean(1)

    def _raw_quantiles(self, steps: Steps) -> np.ndarray:
        W, b = self.params
        return ((self._z(steps) @ W + b) * self.y_sd + self.y_mu).numpy()

    def _calibrate(self, cal: Steps) -> None:
        q, y = self._raw_quantiles(cal), cal.remaining
        n, L = len(y), len(self.levels)
        for i in range(L // 2):
            j = L - 1 - i
            score = np.maximum(q[:, i] - y, y - q[:, j])
            rank = min(1.0, np.ceil((n + 1) * (1 - 2 * self.levels[i])) / n)
            c = float(np.quantile(score, rank, method="higher"))
            self.corrections[i], self.corrections[j] = -c, c

    def predict_distribution(self, steps: Steps) -> RemainingTimeDistribution:
        return RemainingTimeDistribution.from_quantiles(self.levels, self._raw_quantiles(steps) + self.corrections)

    def predict(self, steps: Steps) -> np.ndarray:
        return self.predict_distribution(steps).median()


def default_probes() -> list:
    return [SoftmaxBinProbe(), QuantileProbe()]


COVERAGE_LEVELS = (0.5, 0.8, 0.9)


def _pack(dist: RemainingTimeDistribution) -> np.ndarray:
    """(n, 2K) array holding a distribution, so `metrics.evaluate` can resample it like a prediction."""
    return np.concatenate([dist.knots, dist.cdf], 1)


def _unpack(packed: np.ndarray) -> RemainingTimeDistribution:
    k = packed.shape[1] // 2
    return RemainingTimeDistribution(packed[:, :k], packed[:, k:])


def distribution_metrics(steps: Steps, packed: np.ndarray, levels=COVERAGE_LEVELS) -> dict[str, float]:
    """Metrics of distribution forecasts of remaining time, one per row of `steps` (packed by `_pack`),
    in the form `metrics.evaluate` takes as `metric_fn`. Each comes as `<name>_t0`, at the first
    inference step of each rollout, and `<name>_rollout`, averaged over the inference steps of each
    rollout and then over rollouts (as `metrics.point_metrics` does for MAE).

    coverage_<level>  share of outcomes inside the central interval holding `level` of the mass
    width_<level>     width of that interval, control steps
    crps              continuous ranked probability score, control steps
    nll               negative log density, nats per control step
    mae_median        absolute error of the median, control steps
    """
    dist, y = _unpack(np.asarray(packed, dtype=float)), steps.remaining
    per_row = {}
    for level in levels:
        lo, hi = dist.interval(level)
        per_row[f"coverage_{level}"] = ((lo <= y) & (y <= hi)).astype(float)
        per_row[f"width_{level}"] = hi - lo
    per_row["crps"] = dist.crps(y)
    per_row["nll"] = dist.nll(y)
    per_row["mae_median"] = np.abs(dist.median() - y)
    t0 = steps.t == 0
    _, inv, n = np.unique(steps.rollout, return_inverse=True, return_counts=True)
    out = {}
    for name, v in per_row.items():
        out[f"{name}_t0"] = float(v[t0].mean()) if t0.any() else float("nan")
        out[f"{name}_rollout"] = float(np.mean(np.bincount(inv, v) / n))
    return out


def score_distribution(probes, steps: Steps, levels=COVERAGE_LEVELS, n_boot: int = N_BOOT, seed: int = 0,
                       reference: str | None = QuantileProbe.name, compared=(), compared_steps: Steps | None = None
                       ) -> dict:
    """Score fitted distribution probes on `steps` with `distribution_metrics`, with confidence
    intervals by resampling scenes within task (`metrics.evaluate`). Rollouts whose task time is
    above 280 are saturated: counted and listed, not scored. With both probes, `difference` holds
    each probe's metrics minus the `reference` probe's, with paired intervals.

    `compared` are the same probes, in the same order, fitted on a second feature and scored on
    `compared_steps` (the rows of `steps` with that feature); `paired["<probe> minus <compared>"]`
    holds each probe's metrics minus its compared probe's, on the same scene resamples."""
    sat = saturated(steps)
    out = {
        "n_rollouts": int(len(np.unique(steps.rollout))),
        "n_steps": len(steps),
        "n_saturated_rollouts": int(len(np.unique(steps.rollout[sat]))),
        "saturated_task_times": sorted(float(t) for t in np.unique(steps.task_time[sat])),
    }
    s = steps.subset(~sat)
    out["n_scored_rollouts"], out["n_scored_steps"] = int(len(np.unique(s.rollout))), len(s)
    if not len(s):
        return out
    preds = {p.name: _pack(p.predict_distribution(s)) for p in probes}
    base = list(preds)
    pairs = None
    if compared:
        cs = compared_steps.subset(~sat)
        preds.update({c.name: _pack(c.predict_distribution(cs)) for c in compared})
        pairs = [(p.name, c.name) for p, c in zip(probes, compared)]
    ev = evaluate(
        s, preds, reference=reference if reference in base and len(base) > 1 else None,
        metric_fn=partial(distribution_metrics, levels=levels), n_boot=n_boot, seed=seed, pairs=pairs,
    )
    out.update({k: ev[k] for k in ("n_scenes", "n_boot", "level", "reference", "metrics")})
    if "difference" in ev:
        out["difference"] = {k: v for k, v in ev["difference"].items() if k in base}
    if "paired" in ev:
        out["paired"] = ev["paired"]
    return out


def eval_sets(rollouts: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rollout masks scored per tier; tier 3 is split by suite. Extra noise seeds on the tier-1
    and tier-2 seed scenes (never fitted on) are scored as their own sets: several outcomes per
    scene. Empty sets are left out."""
    succ = rollouts["success"].to_numpy(bool)
    split = rollouts["split"].to_numpy()
    suite = rollouts["suite"].to_numpy()
    extra = (rollouts["noise_seed"].to_numpy() != 0) & (rollouts["execution_horizon"].to_numpy() == HORIZON)
    sets = {"tier1": successful(rollouts, "tier1"), "tier2": successful(rollouts, "tier2")}
    for name in sorted(set(suite[split == "tier3"])):
        sets[f"tier3_{name}"] = successful(rollouts, "tier3") & (suite == name)
    for tier in ("tier1", "tier2"):
        sets[f"{tier}_noise_seeds"] = (split == tier) & extra & succ
    return {k: v for k, v in sets.items() if v.any()}


def evaluate_distribution(
    root: Path | Dataset,
    feature: Feature = DEFAULT_FEATURE,
    cache_dir: Path | None = None,
    workers: int = 1,
    probes: list | None = None,
    levels=COVERAGE_LEVELS,
    n_boot: int = N_BOOT,
    seed: int = 0,
    compare: Feature | None = None,
    rollouts: pd.DataFrame | None = None,
) -> dict:
    """Fit each probe on the fit split (the quantile probe calibrates on the validation split),
    then score them per tier (each tier-3 suite on its own; one suite per set, so task ids are
    unique within a set and scenes resample within task).

    With `compare` (a second feature the dataset holds), a copy of each probe is fitted on it too
    (rows `<probe>_compared`), and each set's `paired` holds every probe minus its copy on the same
    scene resamples. `rollouts` (default the dataset's) is the table the success rates come from:
    every record's, when the dataset holds only some rollouts."""
    ds = root if isinstance(root, Dataset) else load_dataset(root, (feature,), cache_dir, workers)
    fit, cal = successful(ds.rollouts, "fit"), successful(ds.rollouts, "val")
    train, val = ds.steps(fit, feature), ds.steps(cal, feature)
    if len(train) == 0:
        raise ValueError("no successful fit rollouts")
    probes = probes or default_probes()
    compared = [copy.deepcopy(p) for p in probes] if compare is not None else []
    for c in compared:
        c.name = compared_name(c.name)
    jobs = [(p, train, val) for p in probes]
    if compared:
        compared_train, compared_val = ds.steps(fit, compare), ds.steps(cal, compare)
        jobs += [(c, compared_train, compared_val) for c in compared]
    fitted = {}
    for p, rows, calibration in jobs:
        p.fit(rows, calibration=calibration)
        fitted[p.name] = {"penalty": p.penalty, "cv_score": p.cv_score}
        if isinstance(p, QuantileProbe):
            fitted[p.name]["conformal_corrections"] = dict(zip(map(str, p.levels), p.corrections.tolist()))
    tiers = {
        name: score_distribution(probes, ds.steps(mask, feature), levels, n_boot, seed, compared=compared,
                                 compared_steps=ds.steps(mask, compare) if compared else None)
        for name, mask in eval_sets(ds.rollouts).items()
    }
    return {
        "feature": describe_feature(feature),
        **({} if compare is None else {"compared_feature": describe_feature(compare)}),
        "bins": {"width": BIN_WIDTH, "n": N_BINS, "max_remaining": MAX_REMAINING},
        "levels": list(levels),
        "n_boot": n_boot,
        "n_fit_rollouts": int(len(np.unique(train.rollout))),
        "n_fit_steps": len(train),
        "n_val_rollouts": int(len(np.unique(val.rollout))),
        "probes": fitted,
        "tiers": tiers,
        "success_rates": success_rates(ds.rollouts if rollouts is None else rollouts),
    }


def render_distribution(result: dict, title: str = "Distribution probes") -> str:
    """One table per time point (t = 0; averaged over the rollout) with every set and probe, and
    the paired softmax-minus-quantile differences (and, with a compared feature, each probe minus
    its compared copy); 95% intervals resample scenes within task."""

    def cell(m):
        return ci_cell(m, ".3g")

    levels = [str(x) for x in result["levels"]]
    compared = f"{compared_sentence(result['compared_feature'])} " if "compared_feature" in result else ""
    lines = [
        f"# {title}",
        "",
        f"{feature_sentence(result['feature'])} {compared}Fitted on {result['n_fit_rollouts']} successful "
        f"fit rollouts; the quantile probe is conformally calibrated on {result['n_val_rollouts']} validation rollouts. "
        f"Bins: {result['bins']['n']} x {result['bins']['width']} control steps. Rollouts with task time above "
        f"{result['bins']['max_remaining']} are saturated and not scored. Coverage of central intervals; CRPS and MAE "
        f"of the median in control steps; NLL in nats per control step. {interval_sentence(LEVEL, result['n_boot'])}",
    ]
    for when, title in (("t0", "t = 0"), ("rollout", "averaged over each rollout's inference steps")):
        lines += ["", f"## {title}", ""]
        head = ["set", "probe", "scored", "saturated"] + [f"cov {lv}" for lv in levels] + ["CRPS", "NLL", "MAE (median)"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for tier, s in result["tiers"].items():
            for probe in s.get("metrics", {None: None}):
                row = [tier, probe or "-", str(s["n_scored_rollouts"]), str(s["n_saturated_rollouts"])]
                if probe is None:
                    lines.append("| " + " | ".join(row + ["-"] * (len(levels) + 3)) + " |")
                    continue
                m = s["metrics"][probe]
                row += [cell(m[f"coverage_{lv}_{when}"]) for lv in levels]
                row += [cell(m[f"{k}_{when}"]) for k in ("crps", "nll", "mae_median")]
                lines.append("| " + " | ".join(row) + " |")
    diffs = [(t, s) for t, s in result["tiers"].items() if s.get("difference")]
    if diffs:
        lines += ["", "## Softmax minus quantile probe (paired)", "", "| set | CRPS t = 0 | NLL t = 0 | CRPS rollout | NLL rollout |",
                  "|---|---|---|---|---|"]
        for tier, s in diffs:
            for probe, d in s["difference"].items():
                lines.append(f"| {tier} | " + " | ".join(cell(d[k]) for k in ("crps_t0", "nll_t0", "crps_rollout", "nll_rollout")) + " |")
    paired = [(t, s) for t, s in result["tiers"].items() if s.get("paired")]
    if paired:
        lines += ["", "## Each probe minus its compared copy (paired)", "",
                  "| set | difference | CRPS t = 0 | NLL t = 0 | CRPS rollout | NLL rollout |", "|---|---|---|---|---|---|"]
        for tier, s in paired:
            for pair, d in s["paired"].items():
                lines.append(f"| {tier} | {pair} | "
                             + " | ".join(cell(d[k]) for k in ("crps_t0", "nll_t0", "crps_rollout", "nll_rollout")) + " |")
    saturated = {tier: s for tier, s in result["tiers"].items() if s["n_saturated_rollouts"]}
    if saturated:
        lines += ["", "Saturated task times (control steps), by set:"]
    for tier, s in saturated.items():
        lines.append(f"- {tier}: {s['n_saturated_rollouts']} of {s['n_rollouts']} rollouts: "
                     + ", ".join(f"{t:.0f}" for t in s["saturated_task_times"]))
    return "\n".join(lines) + "\n"
