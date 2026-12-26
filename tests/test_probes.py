"""Point probes: the dual solvers for wide features agree with the primal ones; the L1 fit reaches
its optimum; the median baselines."""

import numpy as np
import torch
from scipy.optimize import minimize

from time_probe.analysis.dataset import FeatureSpec, load_dataset
from time_probe.analysis.probes import (DualL1Probe, DualRidgeProbe, ElapsedTimeMedianBaseline, L1Probe, RidgeProbe,
                                        TaskMedianBaseline, _L1Solver)
from time_probe.analysis.splits import successful
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset


def test_dual_ridge_matches_primal_ridge_at_a_fixed_penalty(tmp_path):
    write_synthetic_dataset(tmp_path, SyntheticSpec(tasks=(0, 1), scenes=range(100, 170), seed=7))
    f = FeatureSpec(layer=9, pool="global")
    ds = load_dataset(tmp_path, [f])
    split = {s: ds.steps(successful(ds.rollouts, s), f, dtype=np.float16) for s in ("fit", "tier1")}
    for rel in (1e-3, 1.0):
        dual = DualRidgeProbe(relative_alphas=[rel], chunk=5).fit(split["fit"]).predict(split["tier1"])
        primal = RidgeProbe(relative_alphas=[rel]).fit(split["fit"]).predict(split["tier1"])
        # The Gram matrix is accumulated from float32 chunks: agreement to well under a control step.
        np.testing.assert_allclose(dual, primal, rtol=1e-4, atol=1e-3)


def _small(tmp_path, dtype=np.float32):
    write_synthetic_dataset(tmp_path, SyntheticSpec(tasks=(0, 1), scenes=range(100, 170), seed=7))
    f = FeatureSpec(layer=9, pool="global")
    ds = load_dataset(tmp_path, [f])
    return {s: ds.steps(successful(ds.rollouts, s), f, dtype=dtype) for s in ("fit", "tier1")}


def test_l1_fit_reaches_the_optimum_of_its_objective():
    """Against a generic solver of the same problem (the absolute values split into two bounded parts)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = X @ [3.0, -2.0, 0.0, 1.0] + rng.standard_t(2, size=60) * 4 + 50
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
    solver = _L1Solver(Xt, yt)
    Z = ((Xt - solver.mu) / solver.sd).numpy()
    for alpha in (0.1, 10.0, 1000.0):
        W = solver.weights_all([alpha]).numpy()[:, 0]
        objective = lambda w, b: np.abs(y - b - Z @ w).sum() + alpha * (w**2).sum()
        n, p = Z.shape
        A = np.hstack([Z, np.ones((n, 1)), np.eye(n), -np.eye(n)])
        res = minimize(
            lambda v: v[p + 1:].sum() + alpha * (v[:p] ** 2).sum(),
            np.concatenate([np.zeros(p), [np.median(y)], np.clip(y - np.median(y), 0, None), np.clip(np.median(y) - y, 0, None)]),
            jac=lambda v: np.concatenate([2 * alpha * v[:p], [0], np.ones(2 * n)]),
            bounds=[(None, None)] * (p + 1) + [(0, None)] * (2 * n),
            constraints=[{"type": "eq", "fun": lambda v: A @ v - y, "jac": lambda v: A}],
            method="SLSQP", options={"maxiter": 500, "ftol": 1e-9})
        assert res.success
        assert objective(W[:-1], W[-1]) <= res.fun * (1 + 1e-3)
        assert float(solver.gap.max()) <= 1e-4


def test_l1_probe_with_an_overwhelming_penalty_predicts_the_median(tmp_path):
    split = _small(tmp_path)
    pred = L1Probe(relative_alphas=[1e8]).fit(split["fit"]).predict(split["tier1"])
    np.testing.assert_allclose(pred, np.median(split["fit"].remaining), atol=0.6)


def test_l1_probe_has_a_lower_training_mae_than_ridge_at_a_weak_penalty(tmp_path):
    fit = _small(tmp_path)["fit"]
    mae = {c: np.abs(c(relative_alphas=[1e-4]).fit(fit).predict(fit) - fit.remaining).mean() for c in (L1Probe, RidgeProbe)}
    assert mae[L1Probe] < mae[RidgeProbe]


def test_dual_l1_matches_primal_l1_at_a_fixed_penalty(tmp_path):
    split = _small(tmp_path, np.float16)
    for rel in (1e-3, 1e-1):
        dual = DualL1Probe(relative_alphas=[rel], chunk=5).fit(split["fit"]).predict(split["tier1"])
        primal = L1Probe(relative_alphas=[rel]).fit(split["fit"]).predict(split["tier1"])
        assert np.abs(dual - primal).mean() < 0.05


def test_median_baselines_use_the_task_median_and_count_down(tmp_path):
    split = _small(tmp_path)
    fit, test = split["fit"], split["tier1"]
    start = fit.at_t0()
    med = {k: np.median(start.task_time[start.task_id == k]) for k in np.unique(start.task_id)}
    expected = np.array([med[k] for k in test.task_id])
    np.testing.assert_allclose(TaskMedianBaseline().fit(fit).predict(test), expected)
    np.testing.assert_allclose(ElapsedTimeMedianBaseline().fit(fit).predict(test), expected - test.t)
