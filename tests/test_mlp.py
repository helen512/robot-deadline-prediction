"""The MLP probe under the five loss weightings: the fit, the choice of decay, epochs and beta, the
mean-over-seeds metrics, the comparison with the linear probe and the files."""

import csv
import json

import numpy as np
import pytest

from time_probe.analysis import loss_ablation, mlp
from time_probe.analysis.__main__ import main
from time_probe.analysis.dataset import FeatureSpec, Steps, load_dataset
from time_probe.analysis.loss_ablation import AFTER_T0, VARIANTS, ablation_metrics, run_ablation, write_ablation
from time_probe.analysis.mlp import (LinearMismatch, MLPProbe, choose_decay_and_epochs, fit_mlp_variant,
                                     mean_over_seeds, run_mlp, select_mlp, write_mlp)
from time_probe.analysis.probes import L1Probe
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

FEATURE = FeatureSpec(layer=9, pool="global")
SMALL = dict(decays=(1.0, 10.0), max_epochs=6, seeds=(0, 1))


def _steps(X, remaining, calls=4):
    """Rollouts of `calls` inference steps each, one scene per rollout, with given features and labels."""
    n = len(X) // calls
    t = np.tile(10.0 * np.arange(calls), n)
    rollout = np.repeat(np.arange(n), calls)
    return Steps(X=np.asarray(X, np.float32), rollout=rollout, task_id=np.zeros(len(t), int),
                 scene_id=rollout.copy(), t=t, task_time=remaining + t, remaining=np.asarray(remaining, float))


def _linear_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    return _steps(X, 60 + 10 * X[:, 0] - 5 * X[:, 1] + rng.normal(size=n))


# --- the fit ---------------------------------------------------------------------------------


def test_the_network_has_one_hidden_layer_of_256():
    probe = MLPProbe(**SMALL).fit(_linear_data())
    assert sum(p.numel() for p in probe._nets[0].parameters()) == (5 + 1) * 256 + 257
    assert probe.predict(_linear_data()).shape == (400, 2)


def test_the_same_seed_gives_the_same_fit_and_another_seed_another():
    steps = _linear_data()
    a, b = (MLPProbe(**SMALL).fit(steps) for _ in range(2))
    assert (a.decay, a.epochs) == (b.decay, b.epochs)
    np.testing.assert_array_equal(a.predict(steps), b.predict(steps))
    pred = a.predict(steps)
    assert np.abs(pred[:, 0] - pred[:, 1]).max() > 1e-6


def test_the_fit_does_not_touch_the_global_random_state():
    import torch

    torch.manual_seed(3)
    expected = torch.rand(4)
    torch.manual_seed(3)
    MLPProbe(**SMALL).fit(_linear_data())
    assert torch.equal(torch.rand(4), expected)


def test_zero_weight_rows_do_not_affect_the_fit():
    steps = _linear_data()
    weighting = lambda s: (s.t == 0).astype(float)
    broken = Steps(**steps.__dict__)
    off = steps.t > 0
    broken.X = np.where(off[:, None], 1e3, steps.X).astype(np.float32)
    broken.remaining = np.where(off, -1e4, steps.remaining)
    a, b = (MLPProbe(weighting=weighting, **SMALL).fit(s) for s in (steps, broken))
    assert a.n_rows == 100
    np.testing.assert_array_equal(a.predict(steps), b.predict(steps))
    np.testing.assert_array_equal(a.cv_error, b.cv_error)


def test_scaling_every_weight_does_not_change_the_fit():
    steps = _linear_data()
    a = MLPProbe(weighting=lambda s: np.full(len(s), 8.0), **SMALL).fit(steps)
    np.testing.assert_array_equal(a.predict(steps), MLPProbe(**SMALL).fit(steps).predict(steps))


def test_weights_enter_the_fit():
    """Two label groups on the same features: the fit follows the heavily weighted one."""
    X = np.random.default_rng(0).normal(size=(400, 3))
    steps = _steps(X, np.where(np.tile([True, False, True, False], 100), 50.0, 100.0))
    probe = MLPProbe(weighting=lambda s: np.where(s.remaining == 50, 1.0, 50.0), decays=(1.0,), max_epochs=200,
                     seeds=(0,)).fit(steps)
    assert np.median(probe.predict(steps)) > 80


def test_beta_one_equals_t0_only():
    steps = _linear_data()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(mlp, "DECAYS", (1.0, 10.0))
        m.setattr(mlp, "MAX_EPOCHS", 4)
        m.setattr(mlp, "SEEDS", (0,))
        start = fit_mlp_variant(steps, "t0_only").predict(steps)
        for variant in ("full", "beta_only"):
            np.testing.assert_allclose(fit_mlp_variant(steps, variant, 1.0).predict(steps), start, rtol=1e-6)


def test_a_planted_nonlinear_signal_is_fitted_better_than_by_the_linear_probe():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 4))
    y = 60 + 25 * np.abs(X[:, 0]) + rng.normal(size=2000)
    train, test = _steps(X[:1600], y[:1600]), _steps(X[1600:], y[1600:])
    error = lambda pred: np.abs(pred - test.remaining).mean()
    linear = error(L1Probe().fit(train).predict(test))
    net = MLPProbe(decays=(1.0,), max_epochs=200, seeds=(0,)).fit(train)
    assert error(net.predict(test)[:, 0]) < 0.5 * linear


def test_the_held_out_error_is_the_weighted_error_in_control_steps():
    """A constant feature: each fold predicts about the median of the other folds' rows, so the
    held-out error is about the weighted mean absolute deviation."""
    X = np.zeros((400, 2))
    y = np.random.default_rng(0).normal(100, 10, 400)
    probe = MLPProbe(decays=(1.0,), max_epochs=2, seeds=(0,)).fit(_steps(X, y))
    assert probe.cv_error.shape == (1, 2)
    assert probe.cv_error.min() == pytest.approx(np.abs(y - np.median(y)).mean(), rel=0.1)


def test_decay_and_epochs_come_from_the_lowest_held_out_error():
    err = np.full((3, 5), 9.0)
    err[1, 3] = 5.0
    assert choose_decay_and_epochs(err, (1.0, 3.0, 10.0)) == (3.0, 4)
    # Ties go to the stronger decay, then to fewer epochs.
    err[2, 4] = err[2, 2] = 5.0
    assert choose_decay_and_epochs(err, (1.0, 3.0, 10.0)) == (10.0, 3)


# --- metrics ---------------------------------------------------------------------------------


def test_metrics_are_averaged_over_seeds_not_taken_of_the_average_prediction():
    steps = _linear_data()
    pred = np.stack([steps.remaining + 10, steps.remaining - 10], axis=1)
    m = mean_over_seeds(ablation_metrics)(steps, pred)
    assert m["mae_t0"] == pytest.approx(10.0)  # the average prediction has error 0
    one = ablation_metrics(steps, pred[:, 0])
    assert mean_over_seeds(ablation_metrics)(steps, pred[:, 0]) == pytest.approx(one, nan_ok=True)


def test_intervals_use_the_mean_over_seeds_in_every_replicate():
    """Networks off by +10 and -10 everywhere: every replicate's error is 10, so the interval has no width
    (the error of their average prediction would be 0)."""
    steps = _linear_data()
    offsets = {f"mlp_{v}": np.stack([steps.remaining + 10, steps.remaining - 10], axis=1) for v in VARIANTS}
    preds = {**offsets, **{f"linear_{v}": steps.remaining + 3 for v in VARIANTS}, "task_mean": steps.remaining + 20,
             "task_median": steps.remaining + 20}
    ev = mlp.evaluate_mlp(steps, preds, ablation_metrics, n_boot=20, seed=0)
    assert ev["metrics"]["mlp_full"]["mae_t0"]["ci"] == pytest.approx([10, 10])
    assert ev["paired"]["mlp_full minus linear_full"]["mae_t0"]["ci"] == pytest.approx([7, 7])


# --- the whole step --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlp") / "rollouts"
    root.mkdir()
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1, 7), scenes=range(90, 180), seed=5))
    return root


@pytest.fixture(scope="module")
def ds(root):
    return load_dataset(root, [FEATURE])


@pytest.fixture(scope="module")
def small_grids():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(loss_ablation, "BETAS", (0.1, 0.5, 0.9))
        m.setattr(mlp, "DECAYS", (1.0, 10.0))
        m.setattr(mlp, "MAX_EPOCHS", 3)
        m.setattr(mlp, "SEEDS", (0, 1))
        yield m


@pytest.fixture(scope="module")
def reference(ds, small_grids, tmp_path_factory):
    """The loss ablation of the same data, on disk: what the linear rows must equal."""
    out = tmp_path_factory.mktemp("loss_ablation")
    write_ablation(*run_ablation(ds, FEATURE, n_boot=30), out)
    return out


@pytest.fixture(scope="module")
def result(ds, reference, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    val, tiers = run_mlp(ds, FEATURE, reference, out, n_boot=30)
    return val, tiers, out


def test_both_kinds_of_every_variant_are_scored(result):
    val, tiers, _ = result
    assert set(tiers) == {"tier1", "tier2"}  # the synthetic data has no tier 3
    expected = {f"{k}_{v}" for k in ("mlp", "linear") for v in VARIANTS}
    expected |= {"task_mean", "task_median", "elapsed_time", "elapsed_time_median"}
    for ev in (val["evaluation"], tiers["tier1"]["groups"]["all"], tiers["tier2"]["groups"]["all"]):
        assert set(ev["metrics"]) == expected
        assert {"mlp_full minus linear_full", "mlp_k_only minus mlp_pooled", "mlp_t0_only minus task_median"} <= set(ev["paired"])
        assert "mlp_pooled minus mlp_pooled" not in ev["paired"]
    assert tiers["tier1"]["main_comparison"] == tiers["tier1"]["groups"]["all"]["paired"]["mlp_full minus linear_full"]["mae_t0"]
    assert set(tiers["tier1"]["success_claims"]) == {f"mlp_{v}" for v in VARIANTS}


def test_t0_only_is_blank_after_t0_for_both_kinds(result):
    val, tiers, _ = result
    for ev in (val["evaluation"], tiers["tier1"]["groups"]["all"]):
        for name in ("mlp_t0_only", "linear_t0_only"):
            for part in (ev["metrics"][name], ev["difference"][name], ev["paired"]["mlp_t0_only minus linear_t0_only"],
                         ev["paired"]["mlp_t0_only minus mlp_pooled"]):
                assert np.isfinite(part["mae_t0"]["value"]) and not set(AFTER_T0) & set(part)
        assert np.isfinite(ev["metrics"]["mlp_full"]["mae_online"]["value"])


def test_mlp_rows_carry_the_range_over_seeds_and_linear_rows_do_not(result):
    _, tiers, _ = result
    metrics = tiers["tier1"]["groups"]["all"]["metrics"]
    for v in VARIANTS:
        entry = metrics[f"mlp_{v}"]["mae_t0"]
        lo, hi = entry["seed_range"]
        assert lo <= entry["value"] <= hi and lo < hi
        assert "seed_range" not in metrics[f"linear_{v}"]["mae_t0"]


def test_linear_rows_equal_the_loss_ablation(result, reference):
    val, tiers, _ = result
    old = json.loads((reference / "tier1.json").read_text())["groups"]["all"]
    new = json.loads(json.dumps(tiers["tier1"]["groups"]["all"]))
    for v in VARIANTS:
        assert new["metrics"][f"linear_{v}"] == old["metrics"][v]
    assert val["linear"]["chosen"] == json.loads((reference / "val.json").read_text())["chosen"]


@pytest.mark.parametrize("file", ["val.json", "tier1.json"])
def test_a_linear_difference_stops_the_step(ds, result, reference, tmp_path, file):
    changed = tmp_path / "changed"
    changed.mkdir()
    for p in reference.glob("*.json"):
        (changed / p.name).write_text(p.read_text())
    data = json.loads((changed / file).read_text())
    ev = data["evaluation"] if file == "val.json" else data["groups"]["all"]
    ev["metrics"]["full"]["mae_t0"]["value"] += 1e-9
    (changed / file).write_text(json.dumps(data))
    with pytest.raises(LinearMismatch, match="full"):
        run_mlp(ds, FEATURE, changed, tmp_path / "out", n_boot=30)
    # The validation files are written before a tier is read, so they survive a tier mismatch.
    written = {p.name for p in (tmp_path / "out").glob("*")}
    assert written == (set() if file == "val.json" else {"val.json", "val.md", "val.png", "val.csv"})


def test_the_chosen_beta_has_the_lowest_val_error_of_the_grid(result):
    val, _, _ = result
    for v, c in val["chosen"].items():
        points = {p["beta"]: p for p in val["curve"][v]}
        assert sorted(points) == [0.0, 0.1, 0.5, 0.9, 1.0]
        assert c["beta"] in (0.1, 0.5, 0.9)
        assert points[c["beta"]]["mae_t0"] == min(points[b]["mae_t0"] for b in (0.1, 0.5, 0.9))
        assert "mae_online" not in points[1.0]


def test_the_fit_report_has_the_choices_and_the_fit_split_errors(result):
    val, _, _ = result
    for v in VARIANTS:
        info = val["fitted"][v]
        assert info["decay"] in (1.0, 10.0) and 1 <= info["epochs"] <= 3
        assert info["decay_at_grid_edge"] and info["epochs_at_grid_edge"] == (info["epochs"] == 3)
        assert np.isfinite(info["fit_errors"]["mae_t0"]["value"]) and len(info["fit_errors"]["mae_t0"]["seed_range"]) == 2
    assert "mae_online" not in val["fitted"]["t0_only"]["fit_errors"]


def test_no_tier_is_read_before_beta_is_fixed(ds, result, reference):
    """Scrambling every label and feature outside fit and val leaves the validation result unchanged."""
    val, _, _ = result
    r = ds.rollouts.copy()
    tier = ~r["split"].isin(["fit", "val"]).to_numpy()
    r.loc[tier, "task_time"] = 1.0
    features = {k: np.where(tier[ds.step_rollout][:, None], 99, v).astype(v.dtype) for k, v in ds.features.items()}
    again, _ = select_mlp(type(ds)(r, ds.step_rollout, ds.step_t, features), FEATURE, reference, n_boot=30)
    for k in ("chosen", "curve", "evaluation", "fitted"):
        assert json.dumps(again[k]) == json.dumps(val[k]), k


def test_tier_3_is_scored_pooled_and_per_suite(ds, small_grids, tmp_path):
    """The unseen tasks stand in for tier 3, split over two suites."""
    r = ds.rollouts.copy()
    tier2 = (r["split"] == "tier2").to_numpy()
    r.loc[tier2, "split"] = "tier3"
    r.loc[tier2, "suite"] = np.where(r["scene_id"][tier2] % 2, "libero_spatial", "libero_10")
    changed = type(ds)(r, ds.step_rollout, ds.step_t, ds.features)
    write_ablation(*run_ablation(changed, FEATURE, n_boot=20), tmp_path / "ablation")
    val, tiers = run_mlp(changed, FEATURE, tmp_path / "ablation", tmp_path / "out", n_boot=20)
    assert set(tiers["tier3"]["groups"]) == {"all", "libero_spatial", "libero_10"}
    for ev in tiers["tier3"]["groups"].values():
        assert "seed_range" in ev["metrics"]["mlp_full"]["mae_t0"]
    assert "libero_spatial" in write_mlp(val, tiers, tmp_path / "out")


def test_files_and_command_line(root, result, reference, tmp_path):
    val, tiers, out = result
    report = write_mlp(val, tiers, tmp_path)
    names = {"val.csv", "val.json", "val.md", "val.png", "tier1.json", "tier1.md", "tier2.json", "tier2.md"}
    assert {p.name for p in tmp_path.iterdir()} == names
    with open(tmp_path / "val.csv") as f:
        rows = list(csv.DictReader(f))
    # Per kind: 3 variants without beta, 2 with 5 betas; one chosen beta per family.
    assert len(rows) == 2 * (3 + 2 * 5) and sum(r["chosen"] == "True" for r in rows) == 4
    assert "Main comparison: mlp_full minus linear_full" in report
    row = next(l for l in (tmp_path / "tier1.md").read_text().splitlines() if l.startswith("| mlp_t0_only |"))
    assert row.count("|  |") >= 1
    flags = (tmp_path / "val.md").read_text()
    for what in ("Chosen MLP beta", "Weight decay", "Number of epochs"):
        assert f"{what} at the edge of its grid" in flags
    assert "mlp_t0_only" in flags.split("Weight decay at the edge")[1]  # both decays of the small grid are edges
    chosen = tmp_path / "chosen.json"
    chosen.write_text(json.dumps({"source": FEATURE.source, "layer": FEATURE.layer, "pool": FEATURE.pool}))
    cli = tmp_path / "cli"
    main(["mlp", str(root), "--out", str(cli), "--cache", str(tmp_path / "cache"), "--feature-from", str(chosen),
          "--loss-ablation", str(reference), "--n-boot", "30", "--workers", "1"])
    assert {p.name for p in cli.iterdir()} == names
    assert json.loads((cli / "val.json").read_text())["chosen"] == json.loads(json.dumps(val["chosen"]))
