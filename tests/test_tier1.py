"""Tier-1 evaluation end to end, from a synthetic rollout dataset on disk to MAE at t = 0."""

import json
import subprocess
import sys

import pytest

from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset
from time_probe.analysis.tier1 import tier1_table


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp("planted")
    write_synthetic_dataset(root, SyntheticSpec(signal=1.0, extra_seed_scenes=range(160, 170), seed=1))
    return root


@pytest.fixture(scope="module")
def no_signal(tmp_path_factory):
    root = tmp_path_factory.mktemp("no_signal")
    write_synthetic_dataset(root, SyntheticSpec(signal=0.0, seed=2))
    return root


@pytest.fixture(scope="module")
def planted_table(planted):
    return tier1_table(planted, n_boot=500)


@pytest.fixture(scope="module")
def no_signal_table(no_signal):
    return tier1_table(no_signal, n_boot=500)


def _mae_t0(table):
    return {k: m["mae_t0"]["value"] for k, m in table["evaluation"]["metrics"].items()}


def test_point_probe_beats_task_mean_with_planted_signal(planted_table):
    mae = _mae_t0(planted_table)
    # Planted scene spread is 25 steps; what is left is per-scene and seed noise (about 4 steps).
    assert mae["point_probe"] < 0.5 * mae["task_mean"]


def test_point_probe_does_not_beat_task_mean_without_signal(no_signal_table):
    mae = _mae_t0(no_signal_table)
    assert mae["point_probe"] > 0.95 * mae["task_mean"]


def test_success_claim_passes_with_planted_signal(planted_table):
    claim = planted_table["success_claim"]
    assert claim["pass"] is True
    lo, hi = claim["ci"]
    assert lo <= claim["difference"] <= hi < 0


def test_shuffled_label_control_has_no_within_task_skill(planted_table):
    # The probe explains most of the planted within-task spread; the same probe fitted on task
    # times shuffled within each task explains none of it.
    metrics = planted_table["evaluation"]["metrics"]
    assert metrics["point_probe"]["r2_within_t0"]["value"] > 0.8
    # No skill is an R^2 near zero or below it (noise in the fit to shuffled labels); over synthetic seeds
    # it goes from about -0.16 to +0.07, for the ridge control as for the L1 one.
    assert -0.3 < metrics["shuffled_label"]["r2_within_t0"]["value"] < 0.15


def test_single_permutation_shuffled_control_is_reported_and_has_no_within_task_skill(planted_table):
    # The plan's control is one shuffle of task times within each task; the averaged version
    # (several permutations) is reported next to it.
    metrics = planted_table["evaluation"]["metrics"]
    assert "shuffled_label" in metrics
    single = metrics["shuffled_label_single"]
    assert single["r2_within_t0"]["value"] < 0.15
    # Averaging permutations pulls the control towards the task mean; one permutation is not pulled.
    assert single["mae_t0"]["value"] >= metrics["shuffled_label"]["mae_t0"]["value"]


def test_table_summarises_the_t0_predictions_next_to_the_true_task_times(planted, planted_table):
    metas = [json.loads(p.read_text()) for p in planted.glob("*.json")]
    tier1 = [m["task_time_steps"] for m in metas if m["scene_id"] >= 160 and m["noise_seed"] == 0 and m["success"]]
    ranges = planted_table["t0_predictions"]
    assert ranges["true task time"] == {"mean": pytest.approx(sum(tier1) / len(tier1)), "min": min(tier1),
                                        "max": max(tier1)}
    assert set(ranges) >= {"point_probe", "task_mean"}


def test_table_records_the_geometry_design(planted, planted_table):
    assert planted_table["geometry_fit_on"] == "all_steps"  # the design chosen on validation
    assert tier1_table(planted, n_boot=20, geometry_fit_on="t0")["geometry_fit_on"] == "t0"


def test_geometry_baseline_reads_scene_positions(planted_table, no_signal_table):
    # Synthetic target positions move with the planted scene signal (geometry_signal = 1), even
    # when the activations carry none of it.
    for table in (planted_table, no_signal_table):
        assert table["evaluation"]["metrics"]["geometry"]["r2_within_t0"]["value"] > 0.8


def test_table_has_noise_floor_of_tier1_seed_scenes(planted_table):
    floor = planted_table["noise_floor"]
    assert floor["n_scenes"] > 0
    assert floor["mae_t0"]["ci"][0] <= floor["mae_t0"]["value"] <= floor["mae_t0"]["ci"][1]


def test_table_command_writes_table_and_verdict(planted, tmp_path):
    out = tmp_path / "table"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "table", str(planted), "--out", str(out),
         "--cache", str(tmp_path / "cache"), "--geometry-cache", str(tmp_path / "geo"), "--n-boot", "200"],
        check=True,
    )
    written = json.loads((out / "tier1_table.json").read_text())
    assert set(written["evaluation"]["metrics"]) == {
        "point_probe", "point_probe_l2", "task_mean", "task_median", "elapsed_time", "elapsed_time_median",
        "geometry", "shuffled_label", "shuffled_label_single"}
    assert written["success_claim"]["pass"] is True
    claim = written["success_claim_median"]
    assert claim["reference"] == "task_median" and claim["pass"] is True
    assert "point_probe minus point_probe_l2" in written["evaluation"]["paired"]
    assert written["feature"] == {"source": "vlm", "layer": 9, "pool": "global"}
    report = (out / "tier1_table.md").read_text()
    for row in ("point_probe", "task_mean", "elapsed_time", "geometry", "shuffled_label", "noise floor"):
        assert row in report
    assert "PASS" in report


def test_table_command_takes_the_feature_from_a_selection_file(planted, tmp_path):
    chosen = tmp_path / "chosen.json"
    chosen.write_text(json.dumps({"feature": {"source": "vlm", "layer": 3, "pool": "agentview"}}))
    out = tmp_path / "table"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "table", str(planted), "--out", str(out),
         "--cache", str(tmp_path / "cache"), "--geometry-cache", str(tmp_path / "geo"), "--n-boot", "20", "--feature-from", str(chosen)],
        check=True,
    )
    written = json.loads((out / "tier1_table.json").read_text())
    assert written["feature"] == {"source": "vlm", "layer": 3, "pool": "agentview"}


def test_table_command_takes_a_concatenated_feature_from_the_selection(planted, tmp_path):
    specs = [{"source": "vlm", "layer": 3, "pool": "global"}, {"source": "vlm", "layer": 9, "pool": "global"}]
    chosen = tmp_path / "chosen.json"
    chosen.write_text(json.dumps({"features": specs, "name": "vlm_L03+L09_global"}))  # as select writes it
    out = tmp_path / "table"
    subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "table", str(planted), "--out", str(out),
         "--cache", str(tmp_path / "cache"), "--geometry-cache", str(tmp_path / "geo"), "--n-boot", "20", "--feature-from", str(chosen)],
        check=True,
    )
    written = json.loads((out / "tier1_table.json").read_text())
    assert written["feature"]["features"] == specs
    assert "layer 3+9" in (out / "tier1_table.md").read_text()
    # The planted signal is in layer 9, so the probe on the concatenation still passes.
    assert written["success_claim"]["pass"] is True


def test_success_claim_fails_without_signal(no_signal_table):
    claim = no_signal_table["success_claim"]
    assert claim["pass"] is False
    assert claim["ci"][1] >= 0
