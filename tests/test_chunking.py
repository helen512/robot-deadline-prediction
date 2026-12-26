"""Action-chunking experiment: per-horizon policy measurements and the horizon-10 probe scored at
every horizon, on synthetic rollout datasets."""

import json
import subprocess
import sys

import numpy as np
import pytest

from time_probe.analysis.chunking import chunking_table, deployment_s, horizon1_criterion
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.manifest import CHUNK_HORIZONS, CHUNK_SCENES


def test_deployment_time_is_control_steps_at_20_hz_plus_inference_calls_times_latency():
    # 120 control steps at 20 Hz = 6.0 s; 12 inference calls at 100 ms = 1.2 s.
    assert deployment_s(120, 12, latency_ms=100.0) == pytest.approx(7.2)
    # Element-wise over rollouts: 200 steps = 10 s, 4 calls at 85 ms = 0.34 s.
    np.testing.assert_allclose(
        deployment_s(np.array([120, 200]), np.array([12, 4]), latency_ms=85.0), [6.0 + 1.02, 10.34]
    )


# Seen tasks 0-2. The chunking scenes are the bulk data's scenes 160-189 (same scene draws), at
# horizons 5, 25 and 50. Horizon 50 is planted 30 control steps slower and fails more often;
# horizons 5 and 25 behave like horizon 10.
SHIFT = {5: 0.0, 25: 0.0, 50: 30.0}
FAIL = {5: 0.1, 25: 0.1, 50: 0.5}


@pytest.fixture(scope="module")
def chunking_data(tmp_path_factory):
    bulk = tmp_path_factory.mktemp("bulk")
    chunk = tmp_path_factory.mktemp("chunk")
    write_synthetic_dataset(bulk, SyntheticSpec(seed=1))
    for h in CHUNK_HORIZONS:
        write_synthetic_dataset(
            chunk, SyntheticSpec(seed=1, scenes=CHUNK_SCENES, horizon=h, time_shift=SHIFT[h], fail_rate=FAIL[h])
        )
    return bulk, chunk


@pytest.fixture(scope="module")
def table(chunking_data):
    bulk, chunk = chunking_data
    return chunking_table(bulk, chunk, latency_ms=100.0, n_boot=300)


def test_every_horizon_is_measured_on_the_same_scenes(table):
    assert table["horizons"] == [5, 10, 25, 50]
    assert table["n_scenes"] == 3 * 30
    for h in ("5", "10", "25", "50"):
        assert table["per_horizon"][h]["n_rollouts"] == 90


def test_success_rate_drop_at_horizon_50_is_detected(table):
    rate = table["per_horizon"]["50"]["success_rate"]
    assert 0.35 < rate["value"] < 0.65
    lo, hi = table["difference"]["50-10"]["success_rate"]["ci"]
    assert hi < 0
    lo, hi = table["difference"]["5-10"]["success_rate"]["ci"]
    assert lo <= 0 <= hi


def test_task_time_difference_is_paired_by_scene(table):
    # Same scenes, same scene noise: the planted 30-step (1.5 s) slowdown at horizon 50 comes out
    # with a tight interval; horizon 5 is no slower.
    diff = table["difference"]["50-10"]["task_time_s"]
    assert diff["value"] == pytest.approx(1.5, abs=0.25)
    assert diff["ci"][1] - diff["ci"][0] < 1.0
    lo, hi = table["difference"]["5-10"]["task_time_s"]["ci"]
    assert lo < 0 < hi


def test_inference_calls_scale_with_one_over_horizon(table):
    calls = {h: table["per_horizon"][h]["inference_calls"]["value"] for h in ("5", "10", "25")}
    assert 1.8 < calls["5"] / calls["10"] < 2.2
    assert 2.2 < calls["10"] / calls["25"] < 2.8


def test_deployment_time_adds_latency_per_inference_call(table):
    for h in ("5", "10", "25", "50"):
        row = table["per_horizon"][h]
        expected = row["task_time_s"]["value"] + row["inference_calls"]["value"] * 0.1
        assert row["deployment_s"]["value"] == pytest.approx(expected)


def test_probe_trained_at_horizon_10_is_scored_at_every_horizon(table):
    # The planted scene signal transfers: the probe beats the task mean at horizon 5 ...
    probe5 = table["per_horizon"]["5"]["probe"]
    assert probe5["point_probe"]["mae_t0"]["value"] < 0.5 * probe5["task_mean"]["mae_t0"]["value"]
    # ... but it was fitted on horizon-10 task times, so the 30-step slowdown at horizon 50 is
    # error it cannot see.
    diff = table["difference"]["50-10"]["probe_mae_t0"]
    assert diff["value"] > 15
    assert diff["ci"][0] > 0


def test_command_writes_table_figure_and_horizon_1_criterion(chunking_data, tmp_path):
    bulk, chunk = chunking_data
    latency = tmp_path / "latency.json"
    latency.write_text(json.dumps({"latency_ms": 100.0}))  # as scripts/latency.py writes it
    out = tmp_path / "chunking"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "chunking", str(bulk), str(chunk), "--out", str(out),
         "--latency", str(latency), "--cache", str(tmp_path / "bulk_cache"),
         "--chunk-cache", str(tmp_path / "chunk_cache"), "--n-boot", "100"],
        check=True,
    )
    written = json.loads((out / "chunking.json").read_text())
    assert written["latency_ms"] == 100.0
    assert written["per_horizon"]["50"]["deployment_s"]["value"] == pytest.approx(
        written["per_horizon"]["50"]["task_time_s"]["value"] + 0.1 * written["per_horizon"]["50"]["inference_calls"]["value"])
    assert set(written["horizon1"]["metrics"]) == {"success_rate", "task_time_s", "probe_mae_rollout"}
    report = (out / "chunking.md").read_text()
    for h in ("| 5 |", "| 10 |", "| 25 |", "| 50 |", "5 minus 50", "50 minus 25"):
        assert h in report
    assert "Horizon 1 criterion" in report
    assert (out / "chunking.png").stat().st_size > 0


def _result(**metrics) -> dict:
    """A chunking result with only what the horizon-1 decision reads. Each metric is given as
    (values at horizons 5, 10, 25, 50; intervals of the paired steps 10-5, 25-10, 50-25; interval of
    5-50), and stored under the difference names chunking_table writes ("5-10", "25-10", "50-25",
    "5-50": horizon a minus horizon b)."""
    horizons = [5, 10, 25, 50]
    per_horizon = {str(h): {} for h in horizons}
    difference = {k: {} for k in ("5-10", "25-10", "50-25", "5-50")}
    for m, (values, (s1, s2, s3), ends) in metrics.items():
        for h, v in zip(horizons, values):
            per_horizon[str(h)][m] = {"value": v, "ci": [v, v]}
        for key, ci in (("5-10", [-s1[1], -s1[0]]), ("25-10", s2), ("50-25", s3), ("5-50", ends)):
            difference[key][m] = {"value": sum(ci) / 2, "ci": list(ci)}
    return {"horizons": horizons, "per_horizon": per_horizon, "difference": difference}


TIED = [-0.1, 0.1]
FLAT = {
    "task_time_s": ([6.0, 6.1, 5.9, 6.0], (TIED, TIED, TIED), [-0.3, 0.3]),
    "probe_mae_rollout": ([17.0, 16.5, 17.2, 16.9], (TIED, TIED, TIED), [-1.0, 1.0]),
}
DOWN = [-0.2, -0.05]


def test_horizon_1_criterion_is_met_when_a_measure_moves_one_way_with_a_clear_end_to_end_difference():
    result = _result(success_rate=([0.80, 0.70, 0.60, 0.50], (DOWN, DOWN, DOWN), [0.2, 0.4]), **FLAT)
    decision = horizon1_criterion(result)
    assert decision["criterion_met"] is True
    assert decision["metrics"]["success_rate"]["clear"] is True
    assert decision["metrics"]["success_rate"]["direction"] == "decreasing"
    assert decision["metrics"]["task_time_s"]["clear"] is False


def test_a_step_within_noise_does_not_break_a_trend():
    # Horizons 5 and 10 tie (10 a touch higher by chance); the curve still falls from 5 to 50.
    result = _result(success_rate=([0.63, 0.64, 0.58, 0.41], (TIED, TIED, DOWN), [0.12, 0.35]), **FLAT)
    assert horizon1_criterion(result)["metrics"]["success_rate"]["clear"] is True


def test_horizon_1_criterion_is_not_met_when_a_step_clearly_goes_the_other_way():
    UP = [0.05, 0.2]
    result = _result(success_rate=([0.80, 0.60, 0.70, 0.50], (DOWN, UP, DOWN), [0.2, 0.4]), **FLAT)
    assert horizon1_criterion(result)["criterion_met"] is False


def test_horizon_1_criterion_is_not_met_when_the_end_to_end_interval_includes_zero():
    result = _result(success_rate=([0.72, 0.70, 0.69, 0.68], (TIED, TIED, TIED), [-0.05, 0.13]), **FLAT)
    assert horizon1_criterion(result)["criterion_met"] is False

