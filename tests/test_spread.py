"""Task-time spread across scenes and across noise seeds, on a hand-worked example."""

import pandas as pd
import pytest

from time_probe.analysis.spread import spread_summary

# Seed-0 main-dataset successes of seen tasks 0 and 1 (any seen split). Task 0: 100, 120, 140;
# task 1: 200, 210, 220, 230. Tier-1 seed scenes: task 0 scene 160 at seeds 0-2 (140, 144, 136),
# task 1 scene 161 at seeds 0-2 (220, 226, 214).
ROWS = [
    # suite, task, scene, seed, horizon, task time (None: failed), split
    ("libero_object", 0, 0, 0, 10, 100, "fit"),
    ("libero_object", 0, 130, 0, 10, 120, "val"),
    ("libero_object", 0, 160, 0, 10, 140, "tier1"),
    ("libero_object", 0, 161, 0, 10, None, "tier1"),
    ("libero_object", 0, 160, 1, 10, 144, "tier1"),
    ("libero_object", 0, 160, 2, 10, 136, "tier1"),
    ("libero_object", 0, 160, 0, 25, 400, "tier1"),  # another execution horizon: not the main dataset
    ("libero_object", 1, 1, 0, 10, 200, "fit"),
    ("libero_object", 1, 2, 0, 10, 210, "fit"),
    ("libero_object", 1, 161, 0, 10, 220, "tier1"),
    ("libero_object", 1, 162, 0, 10, 230, "tier1"),
    ("libero_object", 1, 161, 1, 10, 226, "tier1"),
    ("libero_object", 1, 161, 2, 10, 214, "tier1"),
    ("libero_spatial", 0, 0, 0, 10, 70, "tier3"),
    ("libero_spatial", 0, 1, 0, 10, 90, "tier3"),
    ("libero_10", 0, 0, 0, 10, 300, "tier3"),
]


@pytest.fixture
def summary():
    df = pd.DataFrame(ROWS, columns=["suite", "task_id", "scene_id", "noise_seed", "execution_horizon", "task_time",
                                     "split"])
    df["success"] = df["task_time"].notna()
    df["task_time"] = df["task_time"].astype(float)
    df["perturb"] = df["suite"] == "libero_object"
    df["rollout_id"] = [f"r{i}" for i in range(len(df))]
    return spread_summary(df, n_boot=50)


def test_within_task_spread_pools_seed0_successes_of_the_seen_tasks(summary):
    # Squared deviations from each task's mean: 800 (task 0) + 500 (task 1), on 7 - 2 degrees of freedom.
    assert summary["within_task_sd"] == pytest.approx(260 ** 0.5)
    assert summary["per_task"]["0"]["sd"] == pytest.approx(20.0)
    assert summary["per_task"]["1"]["n_rollouts"] == 4


def test_noise_seed_spread_per_task_and_pooled_over_the_tier1_seed_scenes(summary):
    assert summary["per_task"]["0"]["noise_sd"] == pytest.approx(4.0)
    assert summary["per_task"]["1"]["noise_sd"] == pytest.approx(6.0)
    assert summary["noise_sd"]["value"] == pytest.approx(26 ** 0.5)  # (32 + 72) / (2 + 2)
    assert summary["spread_ratio"] == pytest.approx(10 ** 0.5)
    assert summary["per_task"]["0"]["spread_ratio"] == pytest.approx(5.0)


def test_the_pilot_formula_averages_variances_over_tasks_and_scenes(summary):
    pilot = summary["pilot_formula"]
    assert pilot["scene_sd"] == pytest.approx(((400 + 500 / 3) / 2) ** 0.5)
    assert pilot["seed_sd"] == pytest.approx(((16 + 36) / 2) ** 0.5)


def test_task_times_per_set_and_longest_success_per_task(summary):
    times = summary["task_times"]
    assert times["fit"] == {"n_rollouts": 3, "mean": pytest.approx(170.0), "min": 100.0, "max": 210.0}
    assert times["libero_spatial"]["mean"] == pytest.approx(80.0)
    assert times["libero_10"]["max"] == 300.0
    # Over every main-horizon success, extra noise seeds included.
    assert summary["longest_success"] == {"libero_object/0": 144.0, "libero_object/1": 230.0}
