"""Predictors of remaining time (plan: Probes; Evaluation, baselines).

Every predictor has the same interface: `fit(steps)` on the inference steps of training
rollouts (`dataset.Steps`, labels in `remaining`), returning itself, then `predict(steps)`, an
array of remaining control steps, one per row. Predictors that need only task ids or elapsed
time ignore `steps.X`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .dataset import Steps


class Predictor(Protocol):
    name: str

    def fit(self, steps: Steps) -> "Predictor": ...

    def predict(self, steps: Steps) -> np.ndarray: ...

    @property
    def ridge_alpha(self) -> float | None:
        """The fitted ridge penalty, for predictors with one ridge fit; None otherwise."""
        ...


def compared_name(name: str) -> str:
    """The row of a predictor fitted on a second, compared feature (e.g. the chosen VLM feature next
    to the layer-0 input): `<name>_compared`."""
    return f"{name}_compared"


def fitted_alphas(predictors) -> dict[str, dict]:
    """{name: {"ridge_alpha": alpha}} of the fitted predictors that have one ridge penalty."""
    return {p.name: {"ridge_alpha": p.ridge_alpha} for p in predictors if p.ridge_alpha is not None}


class TaskMeanBaseline:
    """Mean training task time of the step's task; the mean over all training rollouts for a task
    not in training. Each rollout counts once. It ignores elapsed time, so it is a remaining-time
    prediction only at t = 0."""

    name = "task_mean"
    ridge_alpha = None
    average = staticmethod(np.mean)

    def fit(self, steps: Steps) -> "TaskMeanBaseline":
        _, first = np.unique(steps.rollout, return_index=True)
        tasks, times = steps.task_id[first], steps.task_time[first]
        self.means = {int(k): float(self.average(times[tasks == k])) for k in np.unique(tasks)}
        self.overall = float(self.average(times))
        return self

    def predict(self, steps: Steps) -> np.ndarray:
        return np.array([self.means.get(int(k), self.overall) for k in steps.task_id])


class TaskMedianBaseline(TaskMeanBaseline):
    """The task-mean baseline with medians: the constant per task with the lowest MAE on the training
    rollouts, so the fair reference for a probe fitted to the absolute error."""

    name = "task_median"
    average = staticmethod(np.median)


def scene_folds(steps: Steps, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Cross-validation fold of each row: scenes are dealt at random into `n_folds` folds, so all
    inference steps of a scene (every rollout of it) fall in one fold."""
    groups = np.unique(steps.scene_groups, return_inverse=True)[1]
    fold_of_group = np.random.default_rng(seed).permutation(groups.max() + 1) % n_folds
    return fold_of_group[groups]


def standardizer(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column means and standard deviations (n - 1) for standardizing features; a constant column
    gets SD 1, so it standardizes to zero."""
    sd = X.std(0)
    return X.mean(0), torch.where(sd > 1e-8, sd, torch.ones_like(sd))


def cross_validate_alpha(alphas: np.ndarray, y: torch.Tensor, fold: torch.Tensor, n_folds: int,
                         predict_held, power: int = 2, weight: torch.Tensor | None = None) -> tuple[float, np.ndarray]:
    """The penalty with the lowest held-out error over the folds, and the mean error of every
    penalty: squared errors, or absolute errors with `power` 1, each row counted `weight` times if
    given. `predict_held(held)` fits on the rows outside the boolean mask `held` and returns (held
    rows, penalties) predictions for the rows inside it."""
    total = torch.zeros(len(alphas), dtype=torch.float64, device=y.device)
    for k in range(n_folds):
        held = fold == k
        error = (predict_held(held) - y[held, None]).abs() ** power
        total += (error if weight is None else error * weight[held, None]).sum(0)
    return float(alphas[int(torch.argmin(total))]), (total / len(y)).cpu().numpy()


class ElapsedTimeBaseline(TaskMeanBaseline):
    """Task-mean task time minus the control steps already elapsed. Equal to the task-mean baseline
    at t = 0; it is the baseline for predictions after t = 0. Not clipped at zero."""

    name = "elapsed_time"

    def predict(self, steps: Steps) -> np.ndarray:
        return super().predict(steps) - steps.t


class ElapsedTimeMedianBaseline(ElapsedTimeBaseline):
    """Task-median task time minus the control steps already elapsed."""

    name = "elapsed_time_median"
    average = staticmethod(np.median)


def count_down_from_start(steps: Steps, predict_start) -> np.ndarray:
    """A prediction made once at t = 0 and counted down: `predict_start(steps at t = 0)` gives each
    rollout's task time, and a later step gets that minus its elapsed steps. The scored steps must
    include each rollout's t = 0 step."""
    t0 = np.flatnonzero(steps.t == 0)
    at_start = dict(zip(steps.rollout[t0], predict_start(steps.subset(t0))))
    missing = set(np.unique(steps.rollout)) - set(at_start)
    if missing:
        raise ValueError(f"{len(missing)} rollouts have no t = 0 step to predict from")
    return np.array([at_start[r] for r in steps.rollout]) - steps.t


GEOMETRY_DESIGNS = ("t0", "all_steps")
GEOMETRY_FIT_ON = "all_steps"  # chosen on validation; see GeometryBaseline


class GeometryBaseline:
    """The task median plus a linear fit on the simulator geometry (`Steps.geometry`: target,
    basket and gripper positions, reach and carry distances; see geometry.py), fitted to the absolute
    error with a ridge penalty, as in L1Probe. Geometry alone does not say which object is the
    target, so the task median comes from the task-median baseline, as it does for the probe from the
    instruction. Two designs (`fit_on`):

      "t0"         a scene-level predictor: the fit of the within-task residual task time on the
                   geometry at t = 0, fitted on the t = 0 steps, counted down after t = 0
      "all_steps"  the counted-down task median plus the fit of its residual on the geometry at each
                   inference step, fitted on all steps, as the probe is (the gripper's position
                   then carries progress through the rollout)

    The design is chosen on the validation split with the feature selection's criterion, val MAE over
    all inference steps (selection.choose_geometry_baseline; results/selection/geometry_baseline.md).
    GEOMETRY_FIT_ON is that choice. On the bulk data all_steps wins, 28.9 against 31.4 steps (paired
    difference -2.4 [-4.2, -0.6]); at t = 0 alone the t0 design is ahead (26.2 against 27.5), not
    reliably (paired +1.3 [-0.6, +3.0])."""

    name = "geometry"

    def __init__(self, fit_on: str | None = None, **ridge_kwargs):
        self.fit_on = GEOMETRY_FIT_ON if fit_on is None else fit_on
        if self.fit_on not in GEOMETRY_DESIGNS:
            raise ValueError(f"fit_on must be one of {GEOMETRY_DESIGNS}, got {self.fit_on!r}")
        self.base = TaskMedianBaseline() if self.fit_on == "t0" else ElapsedTimeMedianBaseline()
        self.ridge = L1Probe(**ridge_kwargs)

    def fit(self, steps: Steps) -> "GeometryBaseline":
        rows = steps.at_t0() if self.fit_on == "t0" else steps
        self.base.fit(rows)
        self.ridge.fit(self._geometry_steps(rows, rows.remaining - self.base.predict(rows)))
        return self

    @property
    def ridge_alpha(self) -> float:
        return self.ridge.alpha

    def _predict_rows(self, steps: Steps) -> np.ndarray:
        return self.base.predict(steps) + self.ridge.predict(self._geometry_steps(steps))

    def predict(self, steps: Steps) -> np.ndarray:
        if self.fit_on == "t0":
            return count_down_from_start(steps, self._predict_rows)
        return self._predict_rows(steps)

    @staticmethod
    def _geometry_steps(steps: Steps, remaining: np.ndarray | None = None) -> Steps:
        if steps.geometry is None:
            raise ValueError("steps carry no geometry; load it with geometry.add_geometry")
        if not np.isfinite(steps.geometry).all():
            raise ValueError("geometry has missing positions (an object of interest without a pose)")
        fields = {**steps.__dict__, "X": steps.geometry}
        if remaining is not None:
            fields["remaining"] = remaining
        return Steps(**fields)


class ShuffledLabelControl:
    """Another predictor (default an L1Probe) fitted after the task times of the training
    rollouts are permuted within each task. Task identity stays informative; the scene does not,
    so the control's within-task skill at t = 0 should be zero.

    It is fitted on the t = 0 steps only. At later steps the rows themselves leak the true task
    time (a rollout has inference steps up to its true task time, not its shuffled one), and a fit
    on all steps learns a spurious negative relation to the scene (within-task R^2 about -0.15 on
    the synthetic data, against about -0.05 at t = 0 only). After t = 0 it counts down from its
    t = 0 prediction (count_down_from_start), as the elapsed-time baseline does from the task mean.

    With `n_permutations = 1` it is the plan's control as written: one shuffle (name
    `shuffled_label_single`). One permutation is by chance correlated with the scenes, and a probe
    that sees the scene fits that chance slope, so its error carries that slope's noise. The default
    averages the predictions of `n_permutations` fits on independent shuffles (name `shuffled_label`).
    Averaging cancels the chance slopes, which pulls the prediction towards the task mean: the
    averaged control is close to the task-mean baseline by construction, and the single shuffle is
    the fairer reading of "no within-task skill"."""

    ridge_alpha = None  # one penalty per permutation

    def __init__(self, make_inner=None, n_permutations: int = 10, seed: int = 0):
        self.make_inner = L1Probe if make_inner is None else make_inner
        self.n_permutations = n_permutations
        self.seed = seed
        self.name = "shuffled_label_single" if n_permutations == 1 else "shuffled_label"

    def fit(self, steps: Steps) -> "ShuffledLabelControl":
        rng = np.random.default_rng(self.seed)
        start = steps.at_t0()  # one row per rollout
        self.fits = []
        for _ in range(self.n_permutations):
            shuffled = start.task_time.copy()
            for k in np.unique(start.task_id):
                idx = np.flatnonzero(start.task_id == k)
                shuffled[idx] = start.task_time[rng.permutation(idx)]
            relabelled = Steps(**{**start.__dict__, "task_time": shuffled, "remaining": shuffled})
            self.fits.append(self.make_inner().fit(relabelled))
        return self

    def predict(self, steps: Steps) -> np.ndarray:
        return count_down_from_start(steps, lambda start: np.mean([f.predict(start) for f in self.fits], axis=0))


# Ridge penalties, as multiples of the number of training rows (features are standardized).
RELATIVE_ALPHAS = tuple(np.logspace(-5, 2, 15))
# Features with tens of thousands of columns (the action expert) need stronger penalties.
WIDE_RELATIVE_ALPHAS = tuple(np.logspace(-5, 4, 19))


class RidgeProbe:
    """Ridge regression of remaining control steps on standardized features, fitted in closed form:
    the point probe with the squared error, reported next to the point probe (L1Probe). The penalty is chosen by cross-validation with folds grouped by scene, scored by
    mean squared error over all inference steps of the held-out scenes."""

    name = "point_probe_l2"
    solver = staticmethod(lambda X, y: _RidgeSolver(X, y))
    cv_power = 2  # held-out error the penalty is chosen on: squared

    def __init__(self, relative_alphas=RELATIVE_ALPHAS, n_folds: int = 5, device: str = "cpu", seed: int = 0):
        self.relative_alphas = np.asarray(relative_alphas, dtype=float)
        self.n_folds = n_folds
        self.device = device
        self.seed = seed

    def fit(self, steps: Steps) -> "RidgeProbe":
        return self._fit(steps)

    def _fit(self, steps: Steps, row_weight: np.ndarray | None = None) -> "RidgeProbe":
        """`row_weight` (only for a solver that takes weights, L1Probe's) weighs each row's error, in
        the fit and in the held-out error the penalty is chosen on."""
        X = torch.as_tensor(steps.X, dtype=torch.float64, device=self.device)
        y = torch.as_tensor(steps.remaining, dtype=torch.float64, device=self.device)
        w = None if row_weight is None else torch.as_tensor(row_weight, dtype=torch.float64, device=self.device)
        fold = torch.as_tensor(scene_folds(steps, self.n_folds, self.seed), device=self.device)
        alphas = self.relative_alphas * len(y)

        def solve(rows):
            return self.solver(X[rows], y[rows], *(() if w is None else (w[rows],)))

        self.alpha, self.cv_error = cross_validate_alpha(
            alphas, y, fold, self.n_folds, lambda held: solve(~held).predict_all(X[held], alphas), self.cv_power, w)
        self._solver = solve(slice(None))
        self._w = self._solver.weights(self.alpha)
        return self

    @property
    def ridge_alpha(self) -> float:
        return self.alpha

    def predict(self, steps: Steps) -> np.ndarray:
        X = torch.as_tensor(steps.X, dtype=torch.float64, device=self.device)
        return self._solver.apply(X, self._w[:, None])[:, 0].cpu().numpy()


class _RidgeSolver:
    """Standardizes on the rows it is built from and solves ridge for any penalty via one
    eigendecomposition of the Gram matrix."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.mu, self.sd = standardizer(X)
        Z = (X - self.mu) / self.sd
        self.y_mean = y.mean()
        self.evals, self.evecs = torch.linalg.eigh(Z.T @ Z)
        self.proj = self.evecs.T @ (Z.T @ (y - self.y_mean))

    def weights_all(self, alphas) -> torch.Tensor:
        a = torch.as_tensor(alphas, dtype=self.evals.dtype, device=self.evals.device)
        return self.evecs @ (self.proj[:, None] / (self.evals.clamp_min(0)[:, None] + a[None]))

    def weights(self, alpha: float) -> torch.Tensor:
        return self.weights_all([alpha])[:, 0]

    def apply(self, X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return ((X - self.mu) / self.sd) @ W + self.y_mean

    def predict_all(self, X: torch.Tensor, alphas) -> torch.Tensor:
        return self.apply(X, self.weights_all(alphas))


class DualRidgeProbe:
    """RidgeProbe for features wider than the training set (the action expert keeps 50 tokens of
    1024 per layer): the same ridge regression as `RidgeProbe`, solved in dual form on the Gram
    matrix of the training rows. The Gram matrix is built in column chunks, so the features may stay
    float16 and are never held in float64. The penalty is chosen by the same scene-grouped
    cross-validation. One difference from `RidgeProbe`: features are scaled by their spread over all
    training rows rather than per fold (no labels are involved); each fold is still centred on its
    own training rows."""

    name = "point_probe_l2_dual"
    solver = staticmethod(lambda K, y: _DualSolver(K, y))
    cv_power = 2

    def __init__(self, relative_alphas=WIDE_RELATIVE_ALPHAS, n_folds: int = 5, device: str = "cpu", seed: int = 0,
                 chunk: int = 4096):
        self.relative_alphas = np.asarray(relative_alphas, dtype=float)
        self.n_folds = n_folds
        self.device = device
        self.seed = seed
        self.chunk = chunk

    def fit(self, steps: Steps) -> "DualRidgeProbe":
        self._X = steps.X
        self.mu, self.sd = _column_stats(steps.X, self.chunk)
        K = self._gram(steps.X)
        y = torch.as_tensor(steps.remaining, dtype=torch.float64, device=self.device)
        fold = torch.as_tensor(scene_folds(steps, self.n_folds, self.seed), device=self.device)

        alphas = self.relative_alphas * len(y)
        self.alpha, self.cv_error = cross_validate_alpha(
            alphas, y, fold, self.n_folds,
            lambda held: self.solver(K[~held][:, ~held], y[~held]).predict_all(K[held][:, ~held], alphas),
            self.cv_power,
        )
        self._solver = self.solver(K, y)
        self._c = self._solver.coefs([self.alpha])
        return self

    @property
    def ridge_alpha(self) -> float:
        return self.alpha

    def predict(self, steps: Steps) -> np.ndarray:
        return self._solver.apply(self._gram(steps.X, self._X), self._c)[:, 0].cpu().numpy()

    def _standardized(self, X: np.ndarray, cols: slice) -> torch.Tensor:
        Z = torch.as_tensor(np.ascontiguousarray(X[:, cols], dtype=np.float32), device=self.device)
        return (Z - self.mu[cols]) / self.sd[cols]

    def _gram(self, A: np.ndarray, B: np.ndarray | None = None) -> torch.Tensor:
        """Inner products of standardized rows of A with those of B (default A), in float64."""
        G = torch.zeros(len(A), len(A if B is None else B), dtype=torch.float64, device=self.device)
        for start in range(0, A.shape[1], self.chunk):
            cols = slice(start, start + self.chunk)
            Za = self._standardized(A, cols)
            Zb = Za if B is None else self._standardized(B, cols)
            G += (Za @ Zb.T).double()
        return G


def _column_stats(X: np.ndarray, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`standardizer` over column chunks, in float64, so a float16 matrix is never held in float64."""
    stats = [standardizer(torch.as_tensor(X[:, start : start + chunk], dtype=torch.float64))
             for start in range(0, X.shape[1], chunk)]
    return tuple(torch.cat([s[i] for s in stats]).float() for i in range(2))


class _DualSolver:
    """Ridge in dual form from the (uncentred) Gram matrix of its training rows: centres the kernel
    on those rows and solves for any penalty via one eigendecomposition."""

    def __init__(self, K: torch.Tensor, y: torch.Tensor):
        self.col_mean = K.mean(0)
        self.all_mean = K.mean()
        Kc = K - self.col_mean[None] - self.col_mean[:, None] + self.all_mean
        self.evals, self.evecs = torch.linalg.eigh(Kc)
        self.y_mean = y.mean()
        self.proj = self.evecs.T @ (y - self.y_mean)

    def coefs(self, alphas) -> torch.Tensor:
        a = torch.as_tensor(alphas, dtype=self.evals.dtype, device=self.evals.device)
        return self.evecs @ (self.proj[:, None] / (self.evals.clamp_min(0)[:, None] + a[None]))

    def apply(self, K_cross: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        Kc = K_cross - self.col_mean[None] - K_cross.mean(1, keepdim=True) + self.all_mean
        return Kc @ C + self.y_mean

    def predict_all(self, K_cross: torch.Tensor, alphas) -> torch.Tensor:
        return self.apply(K_cross, self.coefs(alphas))


# L1 penalties, as multiples of the number of training rows: the penalty lambda of
# mean |error| + lambda ||w||^2. An absolute error of some 15 steps weighs a row about 1/30 as much
# as its squared error does, so these sit below the ridge penalties.
L1_RELATIVE_ALPHAS = tuple(np.logspace(-6, 1, 15))
L1_WIDE_RELATIVE_ALPHAS = tuple(np.logspace(-6, 2, 17))
L1_GAP = 1e-4  # relative duality gap at which an L1 fit is called converged
L1_MAX_ITER = 4000


def fit_l1(U: torch.Tensor, s2: torch.Tensor, y: torch.Tensor, alphas, gap: float = L1_GAP,
           max_iter: int = L1_MAX_ITER, weight: torch.Tensor | None = None
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimizes sum |y - b - Z w| + alpha ||w||^2 for every penalty at once, by ADMM, for centred
    features Z with left singular vectors `U` (columns) and squared singular values `s2`. With
    `weight` (one positive number per row) each row's absolute error is multiplied by it.

    ADMM turns the absolute error into a sequence of ridge fits, each to a target v with penalty
    2 alpha / rho. Returned: the last targets (rows, penalties), their ridge penalties and each
    penalty's final relative duality gap. The solution is the ridge fit of that target with that
    penalty, so the ridge solvers turn it into weights; the intercept is the target's mean."""
    a = torch.as_tensor(np.asarray(alphas, float), dtype=y.dtype, device=y.device)
    n, m = len(y), len(a)
    Y = y[:, None]
    omega = torch.ones_like(Y) if weight is None else weight[:, None]
    scale = (y - y.median()).abs().mean().clamp_min(1e-12)
    rho = torch.full((m,), 1.0, dtype=y.dtype, device=y.device) / scale
    u = (Y - Y.median()).expand(n, m).clone()
    d = torch.zeros_like(u)
    live = torch.arange(m, device=y.device)
    out_v = torch.empty((n, m), dtype=y.dtype, device=y.device)
    out_pen = torch.empty((m,), dtype=y.dtype, device=y.device)
    out_gap = torch.full((m,), float("inf"), dtype=y.dtype, device=y.device)
    for it in range(1, max_iter + 1):
        al = a[live]
        pen = 2 * al / rho
        v = Y - u + d
        c = U.T @ v  # U is orthogonal to the constant vector, so centring v changes nothing here
        g = c * (s2[:, None] / (s2[:, None] + pen))
        f = U @ g + v.mean(0)
        r = Y - f
        h = 1.6 * r + (1 - 1.6) * u  # over-relaxation
        z = h + d
        u_new = torch.sign(z) * (z.abs() - omega / rho).clamp_min(0)
        d = z - u_new
        step = u_new - u
        u = u_new
        if it % 20 == 0 or it == max_iter:
            # Primal objective at (w, b); a feasible dual point is the scaled d, centred
            # and shrunk until it is within the row weights.
            w2 = (c**2 * (s2[:, None] / (s2[:, None] + pen) ** 2)).sum(0)
            primal = (omega * r.abs()).sum(0) + al * w2
            q = rho * d
            q = q - omega * (q.sum(0) / omega.sum())
            q = q / (q.abs() / omega).amax(0).clamp_min(1.0)
            dual = (q * Y).sum(0) - (s2[:, None] * (U.T @ q) ** 2).sum(0) / (4 * al)
            rel = (primal - dual) / primal.clamp_min(1e-12)
            out_v[:, live], out_pen[live], out_gap[live] = v, pen, rel
            keep = rel > gap
            if not keep.any():
                break
            if it % 100 == 0 and it < max_iter // 2:
                # Balance the primal and dual residuals; d is scaled by 1 / rho.
                pr, du = (r - u).norm(dim=0), rho * step.norm(dim=0)
                factor = torch.sqrt((pr / scale / n**0.5) / (du / n**0.5).clamp_min(1e-15)).clamp(0.2, 5.0)
                rho, d = rho * factor, d / factor
            if not keep.all():
                live, rho, u, d = live[keep], rho[keep], u[:, keep], d[:, keep]
    return out_v, out_pen, out_gap


class _L1Solver(_RidgeSolver):
    """`_RidgeSolver` for the absolute error: the weights of every penalty come with their intercept
    as a last row. `weight` weighs each row's absolute error."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None = None):
        super().__init__(X, y)
        self.weight = weight
        Z = (X - self.mu) / self.sd
        keep = self.evals > self.evals[-1] * 1e-12
        self.evals, self.evecs = self.evals[keep], self.evecs[:, keep]
        self.U, self.y = (Z @ self.evecs) / self.evals.sqrt(), y

    def weights_all(self, alphas) -> torch.Tensor:
        v, pen, self.gap = fit_l1(self.U, self.evals, self.y, alphas, weight=self.weight)
        W = self.evecs @ ((self.U.T @ v) * (self.evals.sqrt()[:, None] / (self.evals[:, None] + pen)))
        return torch.cat([W, v.mean(0, keepdim=True)])

    def apply(self, X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        return ((X - self.mu) / self.sd) @ W[:-1] + W[-1]


class _L1DualSolver(_DualSolver):
    """`_DualSolver` for the absolute error: the intercept is the coefficients' last row."""

    def __init__(self, K: torch.Tensor, y: torch.Tensor):
        super().__init__(K, y)
        keep = self.evals > self.evals[-1] * 1e-12
        self.evals, self.evecs, self.y = self.evals[keep], self.evecs[:, keep], y

    def coefs(self, alphas) -> torch.Tensor:
        v, pen, self.gap = fit_l1(self.evecs, self.evals, self.y, alphas)
        C = self.evecs @ ((self.evecs.T @ v) / (self.evals[:, None] + pen))
        return torch.cat([C, v.mean(0, keepdim=True)])

    def apply(self, K_cross: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        Kc = K_cross - self.col_mean[None] - K_cross.mean(1, keepdim=True) + self.all_mean
        return Kc @ C[:-1] + C[-1]


class L1Probe(RidgeProbe):
    """Point probe fitted to the mean absolute error of remaining control steps, the error it is
    scored with, plus the ridge penalty on standardized features. The penalty is chosen by the same
    scene-grouped cross-validation, scored by mean absolute error.

    With `weighting` (steps -> one weight >= 0 per row, such as k_weights or InitialWeight) the mean
    is weighted, in the fit and in the cross-validation. Rows of weight zero are left out, so the
    features are standardized on the remaining rows only; the weights are scaled to average 1 over
    them, so that the penalty grid means the same for every weighting."""

    name = "point_probe"
    solver = staticmethod(_L1Solver)
    cv_power = 1

    def __init__(self, relative_alphas=L1_RELATIVE_ALPHAS, weighting=None, **kwargs):
        super().__init__(relative_alphas, **kwargs)
        self.weighting = weighting

    def fit(self, steps: Steps) -> "L1Probe":
        if self.weighting is None:
            return self._fit(steps)
        w = np.asarray(self.weighting(steps), dtype=float)
        keep = w > 0
        return self._fit(steps.subset(keep), w[keep] / w[keep].mean())


def inference_calls(steps: Steps) -> np.ndarray:
    """Per row, the number of rows of its rollout: K, if `steps` holds all its inference steps."""
    _, inverse, n = np.unique(steps.rollout, return_inverse=True, return_counts=True)
    return n[inverse].astype(float)


def k_weights(steps: Steps) -> np.ndarray:
    """1 / K: every rollout counts once, its inference steps equally."""
    return 1 / inference_calls(steps)


def initial_only_weights(steps: Steps) -> np.ndarray:
    """The initial predictions only."""
    return (steps.t == 0).astype(float)


@dataclass(frozen=True)
class InitialWeight:
    """Row weights that put the share `beta` of the loss on the initial predictions (t = 0) and
    1 - beta on the online ones. With `per_rollout` every rollout counts once and its K - 1 online
    predictions share 1 - beta equally (a rollout with one inference step has weight 1 on it);
    otherwise every online prediction counts equally, so longer rollouts count more."""

    beta: float
    per_rollout: bool

    def __call__(self, steps: Steps) -> np.ndarray:
        t0 = steps.t == 0
        if self.per_rollout:
            K = inference_calls(steps)
            initial, online = np.where(K == 1, 1.0, self.beta), (1 - self.beta) / np.maximum(K - 1, 1)
        else:
            initial, online = self.beta / t0.sum(), (1 - self.beta) / max((~t0).sum(), 1)
        return np.where(t0, initial, online)


class DualL1Probe(DualRidgeProbe):
    """`L1Probe` for features wider than the training set, solved on the Gram matrix."""

    name = "point_probe_dual"
    solver = staticmethod(lambda K, y: _L1DualSolver(K, y))
    cv_power = 1

    def __init__(self, relative_alphas=L1_WIDE_RELATIVE_ALPHAS, **kwargs):
        super().__init__(relative_alphas, **kwargs)
