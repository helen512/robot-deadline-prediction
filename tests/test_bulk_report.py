"""The bulk report checks every manifest entry has a record and summarises the records (issue #5)."""

from __future__ import annotations

import json

import pytest

from time_probe.bulk_report import summarize


def job(rid, set_name="seen", suite="libero_object", task_id=0, scene_id=0, noise_seed=0, horizon=10):
    return {"rollout_id": rid, "suite": suite, "task_id": task_id, "scene_id": scene_id,
            "noise_seed": noise_seed, "execution_horizon": horizon, "set": set_name}


def write_record(d, j, success, npz_bytes=100):
    meta = {k: j[k] for k in ("rollout_id", "suite", "task_id", "scene_id", "noise_seed", "execution_horizon")}
    meta.update(success=success, task_time_steps=120 if success else None)
    (d / f"{j['rollout_id']}.json").write_text(json.dumps(meta))
    (d / f"{j['rollout_id']}.npz").write_bytes(b"x" * npz_bytes)


def test_missing_records_are_listed(tmp_path):
    jobs = [job("a"), job("b"), job("c")]
    write_record(tmp_path, jobs[0], True)
    rep = summarize(jobs, tmp_path)
    assert rep["n_jobs"] == 3
    assert rep["n_records"] == 1
    assert rep["missing"] == ["b", "c"]


def test_success_rate_per_set_counts_failures_as_records(tmp_path):
    jobs = [job("s1"), job("s2"), job("s3"), job("s4"), job("u1", "unseen", task_id=7)]
    for j, ok in zip(jobs, [True, True, True, False, False]):
        write_record(tmp_path, j, ok)
    per_set = summarize(jobs, tmp_path)["per_set"]
    assert per_set["seen"] == {"n_jobs": 4, "n_records": 4, "n_success": 3, "success_rate": 0.75}
    assert per_set["unseen"] == {"n_jobs": 1, "n_records": 1, "n_success": 0, "success_rate": 0.0}


def test_success_rate_per_task_keys_by_suite_and_task(tmp_path):
    jobs = [job("o0a"), job("o0b"), job("o1a", task_id=1),
            job("sp0", "tier3", suite="libero_spatial"), job("l0", "tier3", suite="libero_10")]
    for j, ok in zip(jobs, [True, False, True, True, False]):
        write_record(tmp_path, j, ok)
    per_task = summarize(jobs, tmp_path)["per_task"]
    assert per_task["seen"]["libero_object/t0"]["success_rate"] == 0.5
    assert per_task["seen"]["libero_object/t1"]["success_rate"] == 1.0
    assert per_task["tier3"]["libero_spatial/t0"]["n_success"] == 1
    assert per_task["tier3"]["libero_10/t0"]["n_success"] == 0


def test_crashed_jobs_without_a_record_are_listed_with_their_error(tmp_path):
    jobs = [job("a"), job("b"), job("c")]
    write_record(tmp_path, jobs[0], True)  # crashed once, then rerun successfully
    (tmp_path / "errors.jsonl").write_text(
        json.dumps({"rollout_id": "a", "error": "old"}) + "\n" + json.dumps({"rollout_id": "b", "error": "boom"}) + "\n"
    )
    rep = summarize(jobs, tmp_path)
    assert rep["crashed"] == [{"rollout_id": "b", "error": "boom"}]
    assert rep["n_error_log_entries"] == 2
    assert rep["missing"] == ["b", "c"]


def test_record_disagreeing_with_its_job_is_flagged(tmp_path):
    j = job("a", scene_id=5)
    write_record(tmp_path, {**j, "scene_id": 6}, True)
    rep = summarize([j], tmp_path)
    assert rep["mismatched"] == [{"rollout_id": "a", "field": "scene_id", "job": 5, "record": 6}]


@pytest.mark.parametrize("success, task_time", [(True, None), (False, 150)])
def test_task_time_must_exist_exactly_for_successes(tmp_path, success, task_time):
    j = job("a")
    write_record(tmp_path, j, success)
    meta = json.loads((tmp_path / "a.json").read_text())
    meta["task_time_steps"] = task_time
    (tmp_path / "a.json").write_text(json.dumps(meta))
    assert summarize([j], tmp_path)["inconsistent"] == ["a"]


def test_storage_measures_json_plus_npz_per_record_and_compares_to_estimate(tmp_path):
    jobs = [job("a"), job("b"), job("c")]
    write_record(tmp_path, jobs[0], True, npz_bytes=1000)
    write_record(tmp_path, jobs[1], False, npz_bytes=3000)
    json_bytes = sum((tmp_path / f"{r}.json").stat().st_size for r in "ab")
    st = summarize(jobs, tmp_path, estimate_gb=1e-6)["storage"]
    assert st["n_records"] == 2
    assert st["total_bytes"] == 4000 + json_bytes
    assert st["npz_bytes_min"] == 1000 and st["npz_bytes_max"] == 3000
    assert st["bytes_per_record_mean"] == (4000 + json_bytes) / 2
    assert st["estimate_gb"] == 1e-6
    assert st["total_gb"] == pytest.approx((4000 + json_bytes) / 1e9)
    assert st["ratio_to_estimate"] == pytest.approx(st["total_gb"] / 1e-6)


def test_clean_run_has_empty_problem_lists(tmp_path):
    jobs = [job("a"), job("b")]
    for j in jobs:
        write_record(tmp_path, j, True)
    rep = summarize(jobs, tmp_path)
    assert rep["missing"] == rep["crashed"] == rep["mismatched"] == rep["inconsistent"] == []
    assert rep["n_error_log_entries"] == 0
