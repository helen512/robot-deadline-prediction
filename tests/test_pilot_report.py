"""Pilot pass criteria (plan: Pilot) from a directory of pilot records, on a hand-worked example."""

import json

import pytest

from time_probe.pilot_report import write_pilot_report

# (task, scene, noise seed) -> task time, None for a failure. Task 0: seed-0 times 100, 120, 140 and
# a failure; scene 0 also has seeds 1-4. Task 1: seed-0 times 200-230; scene 0 also has seeds 1-4.
TIMES = {
    (0, 0, 0): 100, (0, 1, 0): 120, (0, 2, 0): 140, (0, 3, 0): None,
    (0, 0, 1): 102, (0, 0, 2): 98, (0, 0, 3): 101, (0, 0, 4): None,
    (1, 0, 0): 200, (1, 1, 0): 210, (1, 2, 0): 220, (1, 3, 0): 230,
    (1, 0, 1): 204, (1, 0, 2): 196, (1, 0, 3): 200, (1, 0, 4): 200,
}


@pytest.fixture
def pilot(tmp_path):
    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    for (task, scene, seed), T in TIMES.items():
        rid = f"libero_object_t{task}_s{scene:04d}_n{seed}_h10"
        meta = {
            "rollout_id": rid, "task_id": task, "scene_id": scene, "noise_seed": seed,
            "success": T is not None, "task_time_steps": T, "instruction": f"task {task}",
            "target_xy": [0.01 * scene, -0.1], "basket_xy": [0.0, 0.25], "scene": {},
            "wall_s": 10.0, "infer_ms_mean": 300.0,
        }
        (rollouts / f"{rid}.json").write_text(json.dumps(meta))
        (rollouts / f"{rid}.npz").write_bytes(b"\0" * 2_000_000)
    return rollouts, tmp_path / "out"


def test_pilot_report_checks_both_criteria(pilot):
    rollouts, out = pilot
    summary = write_pilot_report(rollouts, out)
    t0, t1 = summary["per_task"]["0"], summary["per_task"]["1"]
    # Scene spread: SD of the seed-0 successes. Seed spread: root mean of per-scene variances.
    assert t0["scene_sd_steps"] == pytest.approx(20.0)
    assert t0["seed_sd_steps"] == pytest.approx((8.75 / 3) ** 0.5)
    assert t1["scene_sd_steps"] == pytest.approx((500 / 3) ** 0.5)
    assert t1["seed_sd_steps"] == pytest.approx(8 ** 0.5)
    # Pooled: within-task scene variances averaged over tasks; seed variances over all seed scenes.
    pooled = summary["pooled"]
    assert pooled["scene_sd_steps"] == pytest.approx(((400 + 500 / 3) / 2) ** 0.5)
    assert pooled["seed_sd_steps"] == pytest.approx(((8.75 / 3 + 8) / 2) ** 0.5)
    c = summary["criteria"]
    assert c["success_rate_seed0"] == pytest.approx(7 / 8)
    assert c["passed_success"] and c["passed_spread"] and c["passed"]
    assert summary["npz_mb_mean"] == pytest.approx(2.0)
    for name in ("pilot_summary.json", "report.md", "target_position_vs_task_time.png"):
        assert (out / name).stat().st_size > 0
    assert "Spread criterion (ratio ≥ 2.0): **pass**" in (out / "report.md").read_text()
