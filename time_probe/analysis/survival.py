"""Survival probe of remaining time: failed rollouts as censored, and the STL deadline probability.

The softmax and quantile probes (distribution.py) are fitted only on successful rollouts, so they
describe remaining time *given* success and cannot say how likely a scene is to fail. Here a failed
rollout is right-censored rather than dropped: it ran to the step limit without success, so from an
inference step at elapsed time t we know only that remaining time > limit - t.

`SurvivalProbe` is a discrete-time hazard model in absolute time: 28 bins of 10 control steps from
the first action to the step limit (280), the softmax probe's bins. From the standardized features
at an inference step, a linear map gives one logit per absolute bin a, and

    h_a = sigmoid(logit_a) = P(success in bin a | no success before bin a)

An inference step at elapsed time t (in bin a0 = floor(t / 10)) is a rollout known to be still
running, so its likelihood is conditional on surviving to a0 (left truncation):

    success with task time in bin k:  log h_k + sum_{a0 <= a < k} log(1 - h_a)
    failure (no success by the limit): sum_{a0 <= a < 28} log(1 - h_a)

Indexing the hazards by absolute rather than remaining time lets the bins carry what elapsed time
says about the rollouts still at risk (late in a rollout, more of them are failures), which a linear
map of the features cannot add on its own. On synthetic rollouts, fitting the same model on
remaining-time bins overstated P(success) at t = 0 by 10 points. Inference steps are taken to sit at
bin starts (t a multiple of 10, as at execution horizon 10). Penalty choice, standardization and
L-BFGS fitting are the softmax probe's (`_LinearHead`), with held-out censored NLL as the score.

From the fitted hazards:

- `p_by(steps, x)`: P(remaining <= x), the probability of success within x more control steps.
  With x = T - t this is P(F[0,T] success | activations at t), the STL deadline formula's
  satisfaction probability (STL_formulation), and with x = limit - t it is P(success at all).
- `predict_distribution(steps)`: remaining time conditional on success within the bins, the same
  object the softmax probe returns, so `score_distribution` scores it on successful rollouts.

`CureProbe` is the mixture-cure alternative: a linear logistic head for P(the rollout succeeds at
all | activations at t), fitted on every inference step, times the softmax probe's distribution of
remaining time given success (fitted on successful rollouts, as in distribution.py):

    P(remaining <= x) = P(success) * P(remaining <= x | success)

It keeps "will it fail" and "how long if it works" apart. On synthetic rollouts whose failures are
random, the hazard model tied the chance of success to the scene's speed; the cure model does not.

`deadline_metrics` scores probabilities of a yes/no outcome (Brier, log loss, AUROC, calibration
error, accuracy / precision / recall at a threshold) against base rates.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import Steps
from .distribution import (
    BIN_EDGES,
    BIN_WIDTH,
    MAX_REMAINING,
    N_BINS,
    PENALTIES,
    RemainingTimeDistribution,
    SoftmaxBinProbe,
    _LinearHead,
)
from .probes import standardizer

STEP_LIMIT = MAX_REMAINING  # 280, libero_object's step limit: a failed rollout ran this many control steps


class SurvivalProbe(_LinearHead):
    """Linear discrete-time hazard model over 28 bins of 10 control steps, fitted on successful AND
    failed rollouts (failures censored at the step limit)."""

    name = "survival_probe"

    def __init__(self, step_limit: float = STEP_LIMIT, penalties=PENALTIES, n_folds: int = 5, seed: int = 0,
                 max_iter: int = 300):
        self.step_limit = float(step_limit)
        self.penalties = np.asarray(penalties, dtype=float)
        self.n_folds, self.seed, self.max_iter = n_folds, seed, max_iter

    @property
    def n_abs(self) -> int:
        """Absolute bins up to the step limit."""
        return int(round(self.step_limit / BIN_WIDTH))

    # ------------------------------------------------------------- targets ---

    def targets(self, steps: Steps) -> torch.Tensor:
        """(n, 3): the bin of the inference step (a0), the bin of the task time (k; n_abs for a
        failure, which survived every bin), and the event flag (1 success, 0 failure)."""
        event = ~np.isnan(steps.task_time)
        a0 = np.floor(steps.t / BIN_WIDTH)
        if (a0 >= self.n_abs).any():
            raise ValueError("an inference step is at or after the step limit")
        k = np.where(event, np.clip(np.floor(np.nan_to_num(steps.task_time) / BIN_WIDTH), a0, self.n_abs - 1),
                     self.n_abs)
        return torch.as_tensor(np.stack([a0, k, event.astype(float)], 1), dtype=torch.float64)

    @staticmethod
    def _nll(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Left-truncated, right-censored negative log-likelihood per row (see module docstring)."""
        a0, k, event = y[:, 0].long(), y[:, 1].long(), y[:, 2]
        bins = torch.arange(logits.shape[1], device=logits.device)
        survived = ((bins[None] >= a0[:, None]) & (bins[None] < k[:, None])).to(logits.dtype)
        ll = (survived * F.logsigmoid(-logits)).sum(1)
        at_k = F.logsigmoid(logits.gather(1, k.clamp(max=logits.shape[1] - 1)[:, None])[:, 0])
        return -(ll + event * at_k)

    # ---------------------------------------------------------------- fit ---

    def fit(self, steps: Steps, calibration: Steps | None = None) -> "SurvivalProbe":
        """Fit on all inference steps of `steps`, successful and failed rollouts alike.
        `calibration` is ignored."""
        Z = self._setup(steps)
        self._select_and_fit(Z, self.targets(steps), steps)
        return self

    def _init_params(self, Z, y):
        # Start from the pooled (feature-free) hazard of each absolute bin, over the rows at risk in it.
        a0, k, event = y[:, 0].long(), y[:, 1].long(), y[:, 2]
        at_risk = torch.stack([((a0 <= a) & (k >= a)).sum() for a in range(self.n_abs)]).to(Z.dtype)
        events = torch.stack([((k == a) & (event > 0)).sum() for a in range(self.n_abs)]).to(Z.dtype)
        h = ((events + 0.5) / (at_risk + 1.0)).clamp(1e-4, 1 - 1e-4)
        return torch.zeros(Z.shape[1], self.n_abs, dtype=Z.dtype), torch.log(h / (1 - h))

    def _train_loss(self, logits, y):
        return self._nll(logits, y)

    def _heldout_loss(self, params, Z, y):
        return self._nll(Z @ params[0] + params[1], y)

    # ------------------------------------------------------------ predict ---

    def hazards(self, steps: Steps) -> np.ndarray:
        """(n, n_abs) hazard of each absolute bin."""
        W, b = self.params
        return torch.sigmoid(self._z(steps) @ W + b).numpy()

    def bin_probs(self, steps: Steps) -> tuple[np.ndarray, np.ndarray]:
        """(n, 28) P(success in each bin of REMAINING time | still running at t), and (n,) P(no
        success before the step limit | still running at t)."""
        h = self.hazards(steps)
        a0 = np.floor(steps.t / BIN_WIDTH).astype(int)
        h = np.where(np.arange(self.n_abs)[None] < a0[:, None], 0.0, h)  # survived up to a0: given
        surv = np.cumprod(np.concatenate([np.ones((len(h), 1)), 1 - h], 1), 1)
        p_abs = h * surv[:, :-1]
        idx = a0[:, None] + np.arange(N_BINS)[None]  # remaining bin b is absolute bin a0 + b
        valid = idx < self.n_abs
        probs = np.where(valid, np.take_along_axis(p_abs, np.minimum(idx, self.n_abs - 1), 1), 0.0)
        return probs, surv[:, -1]

    def p_by(self, steps: Steps, x) -> np.ndarray:
        """P(remaining <= x) per row; x in control steps (scalar or per row), mass spread uniformly
        inside each bin. Beyond the last bin it stays at P(success within 280)."""
        probs, _ = self.bin_probs(steps)
        cdf = np.concatenate([np.zeros((len(probs), 1)), np.cumsum(probs, 1)], 1)
        x = np.clip(np.broadcast_to(np.asarray(x, dtype=float), (len(probs),)), 0.0, float(BIN_EDGES[-1]))
        return np.array([np.interp(xi, BIN_EDGES, c) for xi, c in zip(x, cdf)])

    def p_success(self, steps: Steps) -> np.ndarray:
        """P(success before the step limit), from each row's elapsed time."""
        return self.p_by(steps, self.step_limit - steps.t)

    def predict_distribution(self, steps: Steps) -> RemainingTimeDistribution:
        """Remaining time conditional on success within the bins (from_bin_probs renormalizes)."""
        probs, _ = self.bin_probs(steps)
        return RemainingTimeDistribution.from_bin_probs(np.maximum(probs, 1e-300))

    def predict(self, steps: Steps) -> np.ndarray:
        return self.predict_distribution(steps).median()


class _SuccessHead(_LinearHead):
    """Linear logistic regression of "the rollout succeeds" on the standardized features plus one
    indicator per 10-step bin of elapsed time. Among rollouts still running, the share that will
    fail rises steeply with elapsed time (late on, only failures are left), which a linear term in
    the features does not follow; without the indicators P(success) at t = 0 came out 11 points
    high on synthetic rollouts."""

    def __init__(self, penalties, n_folds, seed, max_iter, n_time_bins: int = N_BINS):
        self.penalties = np.asarray(penalties, dtype=float)
        self.n_folds, self.seed, self.max_iter = n_folds, seed, max_iter
        self.n_time_bins = n_time_bins

    def _with_time(self, steps: Steps) -> np.ndarray:
        a0 = np.clip(np.floor(steps.t / BIN_WIDTH).astype(int), 0, self.n_time_bins - 1)
        return np.concatenate([steps.X, np.eye(self.n_time_bins, dtype=steps.X.dtype)[a0]], 1)

    def _setup(self, steps: Steps) -> torch.Tensor:
        X = torch.as_tensor(self._with_time(steps), dtype=torch.float64)
        self.mu, self.sd = standardizer(X)
        return (X - self.mu) / self.sd

    def _z(self, steps: Steps) -> torch.Tensor:
        return (torch.as_tensor(self._with_time(steps), dtype=torch.float64) - self.mu) / self.sd

    def fit(self, steps: Steps) -> "_SuccessHead":
        Z = self._setup(steps)
        y = torch.as_tensor(~np.isnan(steps.task_time), dtype=torch.float64)[:, None]
        self._select_and_fit(Z, y, steps)
        return self

    def _init_params(self, Z, y):
        p = float(y.mean().clamp(1e-4, 1 - 1e-4))
        return torch.zeros(Z.shape[1], 1, dtype=Z.dtype), torch.full((1,), np.log(p / (1 - p)), dtype=Z.dtype)

    def _train_loss(self, logits, y):
        return F.binary_cross_entropy_with_logits(logits, y, reduction="none")[:, 0]

    def _heldout_loss(self, params, Z, y):
        return self._train_loss(Z @ params[0] + params[1], y)

    def predict(self, steps: Steps) -> np.ndarray:
        W, b = self.params
        return torch.sigmoid(self._z(steps) @ W + b).numpy()[:, 0]


class CureProbe:
    """Mixture-cure distribution probe: P(success) from a linear logistic head on all inference
    steps, times the softmax probe's remaining time given success (successful rollouts only)."""

    name = "cure_probe"
    ridge_alpha = None

    def __init__(self, step_limit: float = STEP_LIMIT, penalties=PENALTIES, n_folds: int = 5, seed: int = 0,
                 max_iter: int = 300, timing: SoftmaxBinProbe | None = None):
        self.step_limit = float(step_limit)
        self.head = _SuccessHead(penalties, n_folds, seed, max_iter)
        self.timing = timing if timing is not None else SoftmaxBinProbe(penalties=penalties, n_folds=n_folds,
                                                                        seed=seed, max_iter=max_iter)

    def fit(self, steps: Steps, calibration: Steps | None = None) -> "CureProbe":
        """Fit on all inference steps of `steps`; the timing part sees only the successful ones."""
        self.head.fit(steps)
        self.timing.fit(steps.subset(~np.isnan(steps.task_time)))
        return self

    def p_success(self, steps: Steps) -> np.ndarray:
        return self.head.predict(steps)

    def p_by(self, steps: Steps, x) -> np.ndarray:
        """P(remaining <= x) = P(success) * P(remaining <= x | success), x in control steps."""
        dist = self.timing.predict_distribution(steps)
        x = np.broadcast_to(np.asarray(x, dtype=float), (len(dist),))
        cond = np.array([np.interp(xi, k, c) for xi, k, c in zip(x, dist.knots, dist.cdf)])
        return self.p_success(steps) * cond

    def predict_distribution(self, steps: Steps) -> RemainingTimeDistribution:
        return self.timing.predict_distribution(steps)

    def predict(self, steps: Steps) -> np.ndarray:
        return self.timing.predict(steps)


# ----------------------------------------------------------- yes/no scores ---


def deadline_labels(steps: Steps, deadline: float) -> np.ndarray:
    """Per row: did the rollout succeed by control step `deadline` (F[0,T] success)? Failed rollouts
    did not."""
    return np.nan_to_num(steps.task_time, nan=np.inf) <= deadline


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve by ranks (ties get the average rank); NaN if one class is missing."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    while i < len(sp):  # average ranks over ties
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: |mean p - share of yes| per equal-width probability bin, weighted
    by the bin's share of rows."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(n_bins) if (idx == b).any()))


def deadline_metrics(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Scores of probabilities `p` for yes/no outcomes `y`. `base_*` are the scores of the constant
    forecast p = mean(y) (what a probe must beat); `share_yes` is that rate."""
    p, y = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12), np.asarray(y, dtype=bool)
    yf = y.astype(float)
    base = np.full(len(y), yf.mean())
    pred = p >= threshold
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())

    def logloss(q):
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return float(-(yf * np.log(q) + (1 - yf) * np.log(1 - q)).mean())

    return {
        "n": int(len(y)),
        "share_yes": float(yf.mean()),
        "brier": float(((p - yf) ** 2).mean()),
        "base_brier": float(((base - yf) ** 2).mean()),
        "log_loss": logloss(p),
        "base_log_loss": logloss(base),
        "auroc": auroc(p, y),
        "ece": calibration_error(p, yf),
        "accuracy": float((pred == y).mean()),
        "base_accuracy": float(max(yf.mean(), 1 - yf.mean())),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        # recall of the late / failed rollouts: share of misses flagged as misses
        "miss_recall": float((~pred & ~y).sum() / (~y).sum()) if (~y).any() else float("nan"),
    }
