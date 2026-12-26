"""The STL deadline step as a subcommand: `python -m time_probe.analysis deadline` on a synthetic data
directory writes deadline.json and deadline.md, and is not part of `all` (test_pipeline.OUTPUTS)."""

from __future__ import annotations

import json
import subprocess
import sys

from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

SIGNAL = dict(signal_layer=13, signal_pool="wrist", seed=0)


def test_deadline_subcommand_writes_its_tables(tmp_path):
    root = tmp_path / "bulk" / "rollouts"
    write_synthetic_dataset(root, SyntheticSpec(tasks=(0, 1, 2), **SIGNAL))
    write_synthetic_dataset(root, SyntheticSpec(tasks=(7, 8), scenes=range(60), **SIGNAL))
    spec = tmp_path / "chosen.json"
    spec.write_text(json.dumps({"layer": 13, "pool": "wrist"}))
    out = tmp_path / "deadline"
    proc = subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "deadline", str(root), "--out", str(out), "--feature-from",
         str(spec), "--cache", str(tmp_path / "cache"), "--n-boot", "20", "--workers", "1"],
        capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    res = json.loads((out / "deadline.json").read_text())
    assert {"tier1", "tier2"} <= set(res["p_success"])
    assert set(res["p_success"]["tier1"]) == {"survival_probe", "cure_probe", "task_rate"}
    assert (out / "deadline.md").read_text(encoding="utf-8").startswith("# STL deadline prediction")


def test_generalization_with_perturbed_scenes(tmp_path):
    """--perturbed adds the two perturbed training sets and scores every training set on the perturbed test
    scenes (1030-1039), keeping the stock-scene results where they were."""
    bulk, multi, pert = (tmp_path / d / "rollouts" for d in ("bulk", "multi", "pert"))
    write_synthetic_dataset(bulk, SyntheticSpec(tasks=(0, 1), scenes=range(128), **SIGNAL))
    for suite in ("libero_spatial", "libero_goal", "libero_10"):
        stock = dict(tasks=(0, 1), suite=suite, perturb=False, fail_rate=0.2, **SIGNAL)
        write_synthetic_dataset(bulk if suite != "libero_goal" else multi, SyntheticSpec(scenes=range(20), **stock))
        write_synthetic_dataset(multi, SyntheticSpec(scenes=range(20, 30), **stock))
        write_synthetic_dataset(pert, SyntheticSpec(scenes=range(1000, 1040), **{**stock, "fail_rate": 0.4}))
    spec = tmp_path / "chosen.json"
    spec.write_text(json.dumps({"layer": 13, "pool": "wrist"}))
    out = tmp_path / "generalization"
    proc = subprocess.run(
        [sys.executable, "-m", "time_probe.analysis", "generalization", str(bulk), str(multi), "--perturbed", str(pert),
         "--out", str(out), "--feature-from", str(spec), "--cache", str(tmp_path / "cache_bulk"), "--multi-cache",
         str(tmp_path / "cache_multi"), "--perturbed-cache", str(tmp_path / "cache_pert"), "--n-boot", "10"],
        capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    res = json.loads((out / "generalization.json").read_text())
    conditions = {"object_only", "leave_out", "with_suite", "with_perturbed", "leave_out_perturbed"}
    for suite in ("libero_spatial", "libero_goal", "libero_10"):
        assert set(res["results"][suite]) == conditions
        assert set(res["results_perturbed"][suite]) == conditions
        assert res["n_perturbed"][suite] == {**res["n_perturbed"][suite], "train_rollouts": 60, "test_rollouts": 20}
    assert "perturbed test scenes" in (out / "generalization.md").read_text(encoding="utf-8")
