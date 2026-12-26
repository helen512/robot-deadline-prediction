"""The training-loss ablation: row weights, the weighted L1 fit, the choice of beta and the files."""

import csv
import json

import numpy as np
import pytest
import torch

from time_probe.analysis import loss_ablation
from time_probe.analysis.dataset import FeatureSpec, Steps, load_dataset
from time_probe.analysis.loss_ablation import (AFTER_T0, BETAS, VARIANTS, ablation_metrics, choose_beta, fit_variant,
                                               run_ablation, variant_weighting, write_ablation)
from time_probe.analysis.metrics import point_metrics
from time_probe.analysis.probes import InitialWeight, L1Probe, _L1Solver, initial_only_weights, k_weights
from time_probe.analysis.splits import successful
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

FEATURE = FeatureSpec(layer=9, pool="global")


def _steps(lengths, X=None):
    """One rollout per entry of `lengths` (its inference calls), in rows interleaved by step."""
    rows = sorted(((j, i) for i, k in enumerate(lengths) for j in range(k)))
    t = np.array([10.0 * j for j, _ in rows])
    rollout = np.array([i for _, i in rows])
    task_time = np.array([10.0 * lengths[i] for i in rollout])
    return Steps(X=np.zeros((len(rows), 1), np.float32) if X is None else X, rollout=rollout,
                 task_id=np.zeros(len(rows), int), scene_id=rollout.copy(), t=t, task_time=task_time,
                 remaining=task_time - t)


def test_row_weights_give_each_variants_loss():
    steps = _steps([2, 4, 5])
    e = np.random.default_rng(0).uniform(1, 9, len(steps))
    K = np.array([2, 4, 5])
    t0 = steps.t == 0
    by_rollout = lambda i: (e[(steps.rollout == i) & t0][0], e[(steps.rollout == i) & ~t0])
    beta = 0.3
    expected = {
        "k_only": np.mean([e[steps.rollout == i].mean() for i in range(3)]),
        "beta_only": beta * e[t0].mean() + (1 - beta) * e[~t0].mean(),
        "full": np.mean([beta * a + (1 - beta) / (K[i] - 1) * b.sum() for i, (a, b) in enumerate(map(by_rollout, range(3)))]),
        "t0_only": e[t0].mean(),
    }
    for variant, loss in expected.items():
        w = variant_weighting(variant, beta)(steps)
        assert (w * e).sum() / w.sum() == pytest.approx(loss), variant
    assert variant_weighting("pooled") is None


def test_beta_endpoints_and_a_rollout_of_one_step():
    steps = _steps([1, 3])
    single = steps.rollout == 0
    for beta in (0.0, 0.4, 1.0):
        w = InitialWeight(beta, True)(steps)
        assert w[single] == pytest.approx([1.0]) and w[~single].sum() == pytest.approx(1.0)
    for per_rollout in (False, True):
        np.testing.assert_array_equal(InitialWeight(1.0, per_rollout)(_steps([3, 4])) > 0, _steps([3, 4]).t == 0)


def test_integer_weights_equal_duplicated_rows():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    y = X @ [3.0, -2.0, 0.0, 1.0] + rng.standard_t(2, size=80) * 4 + 50
    w = rng.integers(1, 4, 80)
    X -= np.average(X, axis=0, weights=w)  # both fits then centre (not scale) the same way
    weighted = _L1Solver(torch.as_tensor(X), torch.as_tensor(y), torch.as_tensor(w, dtype=torch.float64))
    Z = ((torch.as_tensor(X) - weighted.mu) / weighted.sd).numpy()
    objective = lambda W, a: (w * np.abs(y - W[-1] - Z @ W[:-1])).sum() + a * (W[:-1] ** 2).sum()
    twice = _L1Solver(torch.as_tensor(np.repeat(X, w, 0)), torch.as_tensor(np.repeat(y, w)))
    for alpha in (0.1, 10.0, 1000.0):
        W = weighted.weights_all([alpha]).numpy()[:, 0]
        assert float(weighted.gap.max()) <= 1e-4
        if alpha == 0.1:  # the penalty is negligible, so the columns' scale does not matter
            D = twice.weights_all([alpha])
            np.testing.assert_allclose(weighted.apply(torch.as_tensor(X), torch.as_tensor(W)[:, None]),
                                       twice.apply(torch.as_tensor(X), D), atol=0.3)
        best = objective(W, alpha)
        for _ in range(200):  # no nearby point is better than the reached gap allows
            assert objective(W + rng.normal(scale=0.05, size=len(W)), alpha) >= best * (1 - 1e-4)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("ablation")
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1, 7), scenes=range(90, 180), seed=5))
    return load_dataset(root, [FEATURE])


def _fit(ds):
    return ds.steps(successful(ds.rollouts, "fit"), FEATURE)


def test_unit_weights_reproduce_the_point_probe(ds):
    train = _fit(ds)
    plain, unit = L1Probe().fit(train), L1Probe(weighting=lambda s: np.full(len(s), 7.0)).fit(train)
    assert plain.alpha == unit.alpha
    np.testing.assert_allclose(plain.predict(train), unit.predict(train), rtol=1e-12)


def test_beta_one_is_the_initial_predictions_only(ds):
    train = _fit(ds)
    start = L1Probe().fit(train.at_t0()).predict(train)
    for probe in (fit_variant(train, "t0_only"), fit_variant(train, "full", 1.0), fit_variant(train, "beta_only", 1.0)):
        np.testing.assert_allclose(probe.predict(train), start, rtol=1e-9)


def test_online_error_leaves_the_initial_prediction_out():
    steps = _steps([2, 4])
    pred = steps.remaining + np.where(steps.t == 0, 100.0, np.where(steps.rollout == 0, 2.0, 4.0))
    m = ablation_metrics(steps, pred)
    assert m["mae_online"] == pytest.approx(3.0) and m["mae_t0"] == pytest.approx(100.0)
    assert {k: v for k, v in m.items() if k != "mae_online"} == pytest.approx(point_metrics(steps, pred), nan_ok=True)


def test_beta_is_the_lowest_error_at_t0_and_never_an_endpoint():
    points = [{"beta": b, "mae_t0": 20.0} for b in (0.0, *BETAS, 1.0)]
    assert choose_beta(points) == BETAS[0]  # a tie
    for p in points:
        p["mae_t0"] = {0.0: 1.0, 1.0: 2.0, 0.4: 10.0}.get(p["beta"], 20.0)
    assert choose_beta(points) == 0.4


@pytest.fixture(scope="module")
def ablation(ds):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(loss_ablation, "BETAS", (0.1, 0.5, 0.9))
        yield (*run_ablation(ds, FEATURE, n_boot=40), m)


def test_variants_are_scored_and_t0_only_is_blank_after_t0(ablation):
    val, tiers, _ = ablation
    assert set(tiers) == {"tier1", "tier2"}  # the synthetic data has no tier 3
    for ev in (val["evaluation"], tiers["tier1"]["groups"]["all"], tiers["tier2"]["groups"]["all"]):
        assert set(VARIANTS) <= set(ev["metrics"])
        t0_only = [ev["metrics"]["t0_only"], ev["difference"]["t0_only"], ev["paired"]["full minus t0_only"],
                   ev["paired"]["t0_only minus pooled"]]
        for part in t0_only:
            assert np.isfinite(part["mae_t0"]["value"]) and not set(AFTER_T0) & set(part)
        assert np.isfinite(ev["metrics"]["full"]["mae_online"]["value"])
    for v, c in val["chosen"].items():
        assert c["beta"] in (0.1, 0.5, 0.9)
        assert [p["beta"] for p in val["curve"][v]] == [0.0, 0.1, 0.5, 0.9, 1.0]


def test_beta_is_chosen_without_reading_a_tier(ds, ablation):
    """Scrambling every label outside fit and val leaves the validation result unchanged."""
    val, _, _ = ablation
    scrambled = load_dataset_copy(ds)
    again, _ = loss_ablation.select_beta(scrambled, FEATURE, n_boot=40)
    assert again["chosen"] == val["chosen"] and again["curve"] == val["curve"]


def load_dataset_copy(ds):
    r = ds.rollouts.copy()
    r.loc[~r["split"].isin(["fit", "val"]), "task_time"] = 1.0
    return type(ds)(r, ds.step_rollout, ds.step_t, ds.features)


def test_files(ablation, tmp_path):
    val, tiers, _ = ablation
    report = write_ablation(val, tiers, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"val.csv", "val.json", "val.md", "val.png", "tier1.json",
                                                    "tier1.md", "tier2.json", "tier2.md"}
    with open(tmp_path / "val.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 + 2 * 5 and sum(r["chosen"] == "True" for r in rows) == 2
    row = next(l for l in (tmp_path / "tier1.md").read_text().splitlines() if l.startswith("| t0_only |"))
    assert row.count("|  |") >= 1  # blank cells after t = 0
    assert "Main comparison: full minus pooled" in report
    assert json.loads((tmp_path / "tier1.json").read_text())["success_claims"]["full"]["task_median"]["probe"] == "full"
