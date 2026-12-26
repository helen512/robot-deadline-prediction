"""Distribution probes: interval coverage, CRPS and NLL, from synthetic rollouts on disk."""

import json
import subprocess
import sys

import numpy as np
import pytest

from time_probe.analysis.dataset import load_dataset
from time_probe.analysis.distribution import (
    N_BINS,
    RemainingTimeDistribution,
    SoftmaxBinProbe,
    evaluate_distribution,
    score_distribution,
)
from time_probe.analysis.splits import successful
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset


def test_uniform_bins_give_the_uniform_distribution_on_0_to_280():
    dist = RemainingTimeDistribution.from_bin_probs(np.full((3, N_BINS), 1 / N_BINS))
    y = np.array([0.0, 70.0, 200.0])
    # Uniform on [0, L]: CRPS(y) = (y^3 + (L - y)^3) / (3 L^2), density 1 / L.
    L = 280.0
    assert dist.crps(y) == pytest.approx((y**3 + (L - y) ** 3) / (3 * L**2), rel=1e-6)
    assert dist.nll(y) == pytest.approx(np.full(3, np.log(L)))
    assert dist.median() == pytest.approx(np.full(3, 140.0))
    lo, hi = dist.interval(0.8)
    assert lo == pytest.approx(np.full(3, 28.0)) and hi == pytest.approx(np.full(3, 252.0))


def test_a_one_bin_distribution_covers_only_its_bin():
    p = np.zeros((2, N_BINS))
    p[:, 5] = 1.0  # all mass on [50, 60)
    dist = RemainingTimeDistribution.from_bin_probs(p)
    lo, hi = dist.interval(0.9)
    assert lo == pytest.approx([50.5, 50.5]) and hi == pytest.approx([59.5, 59.5])
    assert dist.covers(np.array([55.0, 61.0]), 0.9).tolist() == [True, False]
    # Uniform on one 10-step bin: CRPS at its centre is L / 12 with L = 10.
    assert dist.crps(np.array([55.0]))[0] == pytest.approx(10 / 12, rel=1e-6)


# Well specified: remaining time is linear in the signal-layer activation plus Gaussian noise of
# constant spread (per-scene and per-seed noise, wider than one 10-step bin).
WELL_SPECIFIED = SyntheticSpec(tasks=tuple(range(7)), signal=1.0, scene_noise=12.0, seed_noise=8.0, fail_rate=0.0, seed=3)


@pytest.fixture(scope="module")
def well_specified_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("well_specified")
    write_synthetic_dataset(root, WELL_SPECIFIED)
    return root


@pytest.fixture(scope="module")
def well_specified(well_specified_root):
    return evaluate_distribution(well_specified_root, n_boot=200)


@pytest.mark.parametrize("probe", ["softmax_probe", "quantile_probe"])
@pytest.mark.parametrize("when", ["t0", "rollout"])
def test_interval_coverage_is_close_to_nominal_on_well_specified_data(well_specified, probe, when):
    metrics = well_specified["tiers"]["tier1"]["metrics"][probe]
    for level in well_specified["levels"]:
        cov = metrics[f"coverage_{level}_{when}"]
        assert cov["value"] == pytest.approx(level, abs=0.08), (level, cov)
        lo, hi = cov["ci"]
        assert lo <= cov["value"] <= hi


def test_crps_and_nll_are_those_of_a_calibrated_gaussian(well_specified):
    # Errors are Gaussian here. For a calibrated Gaussian forecast of SD s, the median's absolute
    # error averages s * sqrt(2 / pi), CRPS averages s / sqrt(pi) = MAE / sqrt(2), and NLL averages
    # 0.5 * log(2 pi e s^2). So a sharp, calibrated probe hits both from its own MAE.
    for probe in ("softmax_probe", "quantile_probe"):
        m = well_specified["tiers"]["tier1"]["metrics"][probe]
        mae = m["mae_median_t0"]["value"]
        sd = mae * np.sqrt(np.pi / 2)
        assert m["crps_t0"]["value"] == pytest.approx(mae / np.sqrt(2), rel=0.1), probe
        assert m["nll_t0"]["value"] == pytest.approx(0.5 * np.log(2 * np.pi * np.e * sd**2), abs=0.15), probe


def test_a_task_time_above_280_is_flagged_saturated_and_not_scored(well_specified_root):
    ds = load_dataset(well_specified_root)
    probe = SoftmaxBinProbe(penalties=(1e-4,)).fit(ds.steps(successful(ds.rollouts, "fit")))
    steps = ds.steps(successful(ds.rollouts, "tier1"))
    long = steps.rollout == steps.rollout[0]
    steps.task_time[long] = 300.0  # a libero_10-like task time, beyond the last bin
    steps.remaining[long] = 300.0 - steps.t[long]

    scores = score_distribution([probe], steps, n_boot=50)
    assert scores["n_saturated_rollouts"] == 1
    assert scores["saturated_task_times"] == [300.0]
    assert scores["n_scored_steps"] == len(steps) - long.sum()
    rest = score_distribution([probe], steps.subset(~long), n_boot=50)
    assert rest["n_saturated_rollouts"] == 0
    for metric in ("crps_t0", "nll_t0", "mae_median_t0", "crps_rollout"):
        assert scores["metrics"][probe.name][metric] == rest["metrics"][probe.name][metric]


def test_command_writes_scores_per_tier_for_both_probes(well_specified_root, tmp_path):
    out = tmp_path / "distribution"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "distribution", str(well_specified_root), "--out", str(out),
         "--cache", str(tmp_path / "cache"), "--n-boot", "50", "--workers", "1"],
        check=True,
    )
    written = json.loads((out / "distribution.json").read_text())
    assert written["feature"] == {"source": "vlm", "layer": 9, "pool": "global"}
    metrics = written["tiers"]["tier1"]["metrics"]
    assert set(metrics) == {"softmax_probe", "quantile_probe"}
    for metric in ("coverage_0.8_t0", "crps_t0", "nll_t0", "crps_rollout"):
        assert set(metrics["quantile_probe"][metric]) == {"value", "ci"}
    assert (out / "distribution.md").exists()
