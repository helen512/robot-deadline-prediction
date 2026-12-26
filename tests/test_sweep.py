"""The L1 layer x pooling sweep: both errors for every candidate, its files, and nothing chosen."""

import csv

import pytest

from time_probe.analysis.sweep import run_sweep, write_sweep
from time_probe.analysis.synthetic import SyntheticSpec, write_synthetic_dataset

SPEC = SyntheticSpec(tasks=(0, 1), scenes=range(100, 160), signal_layer=13, signal_pool="wrist",
                     expert_signal_layer=11, seed=3)


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    root = tmp_path_factory.mktemp("sweep")
    write_synthetic_dataset(root, SPEC)
    return run_sweep(root)


def test_every_candidate_has_both_errors_and_the_planted_one_wins(sweep):
    assert len(sweep["sweep"]) == 72 and len(sweep["concat"]) == 4 and len(sweep["expert"]) == 4
    for r in (*sweep["sweep"], *sweep["concat"], *sweep["expert"], *sweep["baselines"]):
        assert r["val_mae"] > 0 and r["val_mae_t0"] > 0
    for error in ("val_mae", "val_mae_t0"):
        assert min(sweep["sweep"], key=lambda r: r[error])["name"] == "vlm_L13_wrist"


def test_files_are_written_and_nothing_is_chosen(sweep, tmp_path):
    report = write_sweep(sweep, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {f"sweep_l1.{e}" for e in ("csv", "json", "md", "png")}
    with open(tmp_path / "sweep_l1.csv") as f:
        assert len(list(csv.DictReader(f))) == 72
    assert "Val MAE at t = 0" in report and "elapsed_time_median" in report
