"""Survival probe (failed rollouts censored) and the yes/no deadline scores, on synthetic rollouts."""

import numpy as np
import pytest
import torch

from time_probe.analysis.dataset import Steps, load_dataset
from time_probe.analysis.distribution import N_BINS
from time_probe.analysis.splits import in_split, successful
from time_probe.analysis.survival import (
    CureProbe,
    SurvivalProbe,
    auroc,
    calibration_error,
    deadline_labels,
    deadline_metrics,
)
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset


def _steps(t, task_time):
    t = np.asarray(t, dtype=float)
    task_time = np.asarray(task_time, dtype=float)
    n = len(t)
    return Steps(X=np.zeros((n, 1), np.float32), rollout=np.arange(n), task_id=np.zeros(n, int),
                 scene_id=np.arange(n), t=t, task_time=task_time, remaining=task_time - t)


# ------------------------------------------------------------------ unit ----


def test_targets_censor_failures_at_the_step_limit():
    steps = _steps(t=[0, 30, 30], task_time=[47, np.nan, 300])
    y = SurvivalProbe().targets(steps).numpy()
    # (bin of t, bin of task time, success): a success at 47 is in absolute bin 4; a failure at t = 30
    # survives bins 3..27 (k = 28); a success beyond the limit lands in the last bin
    assert y.tolist() == [[0, 4, 1], [3, N_BINS, 0], [3, N_BINS - 1, 1]]


def test_censored_nll_matches_the_hand_computation():
    a = 0.3
    logits = torch.full((2, N_BINS), a, dtype=torch.float64)
    y = torch.tensor([[0, 2, 1], [1, 3, 0]], dtype=torch.float64)
    h = 1 / (1 + np.exp(-a))
    nll = SurvivalProbe._nll(logits, y).numpy()
    assert nll[0] == pytest.approx(-(2 * np.log(1 - h) + np.log(h)))  # from t = 0: survive bins 0, 1; event in 2
    assert nll[1] == pytest.approx(-2 * np.log(1 - h))  # from bin 1: survive bins 1, 2, then censored


def test_bin_probabilities_and_the_beyond_mass_add_to_one_and_p_by_is_a_cdf():
    probe = SurvivalProbe()
    probe.mu, probe.sd = torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    probe.params = (torch.zeros(1, N_BINS, dtype=torch.float64), torch.linspace(-4, 0, N_BINS, dtype=torch.float64))
    steps = _steps(t=[0, 100], task_time=[50, np.nan])
    probs, beyond = probe.bin_probs(steps)
    assert probs.sum(1) + beyond == pytest.approx([1.0, 1.0])
    xs = np.arange(0, 300, 5.0)
    ps = np.stack([probe.p_by(steps, x) for x in xs])
    assert (np.diff(ps, axis=0) >= -1e-12).all()
    assert ps[0] == pytest.approx([0.0, 0.0])
    assert probe.p_by(steps, 1e9) == pytest.approx(1 - beyond)
    # P(success at all) uses each row's own budget: 280 steps at t = 0, 180 at t = 100
    assert probe.p_success(steps) == pytest.approx([probe.p_by(steps, 280)[0], probe.p_by(steps, 180)[1]])


def test_deadline_labels_count_a_failure_as_a_miss():
    steps = _steps(t=[0, 0, 0], task_time=[100, 200, np.nan])
    assert deadline_labels(steps, 150).tolist() == [True, False, False]


def test_yes_no_scores_on_known_inputs():
    y = np.array([1, 1, 0, 0, 1], bool)
    perfect = deadline_metrics(y.astype(float), y)
    assert perfect["brier"] == pytest.approx(0, abs=1e-12) and perfect["auroc"] == 1.0
    assert perfect["accuracy"] == perfect["precision"] == perfect["recall"] == perfect["miss_recall"] == 1.0
    const = deadline_metrics(np.full(5, 0.6), y)
    assert const["auroc"] == 0.5 and const["brier"] == pytest.approx(const["base_brier"])
    assert const["recall"] == 1.0 and const["miss_recall"] == 0.0 and const["base_accuracy"] == 0.6
    assert auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], bool)) == 0.75
    assert calibration_error(np.full(4, 0.25), np.array([1, 0, 0, 0], float)) == pytest.approx(0.0)


# ------------------------------------------------------------- synthetic ----

# Scene signal in the activations, and 30% of rollouts fail at random.
FAILING = SyntheticSpec(tasks=(0, 1, 2, 3), signal=1.0, scene_noise=8.0, seed_noise=6.0, fail_rate=0.3, seed=5)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp("failing")
    write_synthetic_dataset(root, FAILING)
    ds = load_dataset(root)
    fit = ds.steps(in_split(ds.rollouts, "fit"))  # failed rollouts included
    probes = {
        "survival_probe": SurvivalProbe(penalties=(1e-4, 1e-2)).fit(fit),
        "cure_probe": CureProbe(penalties=(1e-4, 1e-2)).fit(fit),
    }
    return ds, probes


def _tier1_t0(ds):
    return ds.steps(in_split(ds.rollouts, "tier1")).at_t0()


@pytest.mark.parametrize("name", ["survival_probe", "cure_probe"])
def test_probability_of_success_matches_the_success_rate(fitted, name):
    ds, probes = fitted
    t0 = _tier1_t0(ds)
    observed = float(np.mean(~np.isnan(t0.task_time)))
    assert probes[name].p_success(t0).mean() == pytest.approx(observed, abs=0.06)


def test_cure_probe_does_not_tie_success_to_speed(fitted):
    # failures are random here, so no rollout should look much safer than another
    ds, probes = fitted
    assert probes["cure_probe"].p_success(_tier1_t0(ds)).std() < 0.08


@pytest.mark.parametrize("name", ["survival_probe", "cure_probe"])
def test_deadline_probability_has_skill(fitted, name):
    ds, probes = fitted
    t0 = _tier1_t0(ds)
    T = float(np.nanmedian(t0.task_time))
    m = deadline_metrics(probes[name].p_by(t0, T - t0.t), deadline_labels(t0, T))
    assert m["auroc"] > 0.75
    assert m["brier"] < 0.85 * m["base_brier"]


def test_cure_probe_deadline_probability_is_calibrated(fitted):
    ds, probes = fitted
    t0 = _tier1_t0(ds)
    T = float(np.nanmedian(t0.task_time))
    m = deadline_metrics(probes["cure_probe"].p_by(t0, T - t0.t), deadline_labels(t0, T))
    assert m["ece"] < 0.08


def test_cure_probe_conditional_distribution_covers_successful_rollouts(fitted):
    ds, probes = fitted
    steps = ds.steps(successful(ds.rollouts, "tier1"))
    dist = probes["cure_probe"].predict_distribution(steps)
    # the softmax probe runs slightly wide here (as on the real tier 1: 57% at nominal 50%)
    for level in (0.5, 0.8, 0.9):
        assert dist.covers(steps.remaining, level).mean() == pytest.approx(level, abs=0.1)


def test_fitting_only_on_successes_overstates_the_chance_of_success(fitted):
    """The bias the censoring fixes: a hazard model that never sees a failure says every rollout
    succeeds within the bins."""
    ds, probes = fitted
    probe = probes["survival_probe"]
    naive = SurvivalProbe(penalties=(1e-4,)).fit(ds.steps(successful(ds.rollouts, "fit")))
    t0 = _tier1_t0(ds)
    observed = float(np.mean(~np.isnan(t0.task_time)))
    assert naive.p_success(t0).mean() > observed + 0.2
    assert abs(probe.p_success(t0).mean() - observed) < abs(naive.p_success(t0).mean() - observed)
